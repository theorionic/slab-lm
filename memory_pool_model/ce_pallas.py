"""Fused output projection + cross-entropy for TPU (Pallas): the [tokens, vocab] logits never leave VMEM.

The model's loss reads logits = x E^T (tied embedding E [V, D]) from a [N, V] tensor in HBM: at 8,192 tokens x
65,536 vocab that is 537M values, written once and read back by every reduction (max, sum of exp, target pick,
argmax for acc, max |logit|), then the [N, V] gradient is written and read by two matmuls. Those passes are
memory-bound and leave the MXU idle. Here the element-wise work runs on the VPU inside the matmul kernels, where it
overlaps the MXU:

forward (kernel A, grid token blocks x vocab blocks, flash-attention style over the vocabulary):
    online max / sum of exp -> lse, the target logit, max and min logit, and for training
    dx = softmax(x E^T) E - E[target], accumulated online like attention with keys = values = E
backward (kernel B, grid vocab blocks x token blocks):
    recompute the logits block, p = exp(s - lse), dE += (g * (p - onehot))^T x

MXU work: 4 [N, V, D] matmuls (XLA: 3) and no [N, V] tensor in HBM.

MEMPOOL_CE_STORE_P=1 (opt-in): 3 matmuls, one [N, V] bfloat16 tensor in HBM. The forward kernel already rounds its
softmax block p = exp(s - m_running) to the compute dtype for the p @ E product; it now also writes that block out
(with the running max m_ij of every vocabulary block), and the backward replaces its logits recompute (matmul 4) by
reading it: the final probabilities are p~ x exp(m_ij - lse_i), applied as a per-(token, block) factor g_i exp(m_ij -
lse_i) before the cast. Precision: p~ is rounded once (the old backward rounds d = g (p - onehot) once, too); the target
column (where p - 1 is a difference of nearly equal numbers) is taken out of the matmul and added back exactly: its
stored p~ term is subtracted at the same rounding and g (p_t - 1) x added, one scatter of N rows.

Under data parallelism (`mesh`, tokens sharded over its "data" axis) the kernels run per device in shard_map, and
the backward sums the embedding gradient over the devices explicitly.

Tests and benchmarks: experiments/fused_ce.py.
"""
from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import perfdebug

VMEM_LIMIT = 96 * 2**20
NT = (((1,), (1,)), ((), ()))  # contract the last dims: a @ b.T


def _fwd_kernel(x_ref, e_ref, tgt_ref, *refs, vb, vocab, with_dx, store_p=False):
    if store_p:
        lse_ref, tl_ref, mx_ref, mn_ref, dx_ref, p_ref, mb_ref, m_s, l_s, t_s, mn_s, acc_s = refs
    elif with_dx:
        lse_ref, tl_ref, mx_ref, mn_ref, dx_ref, m_s, l_s, t_s, mn_s, acc_s = refs
    else:
        lse_ref, tl_ref, mx_ref, mn_ref, m_s, l_s, t_s, mn_s = refs
    j = pl.program_id(1)

    @pl.when(j == 0)
    def _():
        m_s[...] = jnp.full(m_s.shape, -jnp.inf, jnp.float32)
        mn_s[...] = jnp.full(mn_s.shape, jnp.inf, jnp.float32)
        l_s[...] = jnp.zeros(l_s.shape, jnp.float32)
        t_s[...] = jnp.zeros(t_s.shape, jnp.float32)
        if with_dx:
            acc_s[...] = jnp.zeros(acc_s.shape, jnp.float32)

    e = e_ref[...]
    s = lax.dot_general(x_ref[...], e, NT, preferred_element_type=jnp.float32)  # [tb, vb]
    col = j * vb + lax.broadcasted_iota(jnp.int32, s.shape, 1)
    padded = vocab % vb != 0
    if padded:
        s_max = jnp.where(col < vocab, s, -jnp.inf)
        s_min = jnp.where(col < vocab, s, jnp.inf)
    else:
        s_max = s_min = s
    t_s[...] += jnp.sum(jnp.where(col == tgt_ref[...], s, 0.0), axis=1, keepdims=True)
    mn_s[...] = jnp.minimum(mn_s[...], jnp.min(s_min, axis=1, keepdims=True))
    m_old = m_s[...]
    m_new = jnp.maximum(m_old, jnp.max(s_max, axis=1, keepdims=True))
    p = jnp.exp(s_max - m_new)
    alpha = jnp.exp(m_old - m_new)
    l_s[...] = alpha * l_s[...] + jnp.sum(p, axis=1, keepdims=True)
    m_s[...] = m_new
    if with_dx:
        pb = p.astype(e.dtype)
        acc_s[...] = alpha * acc_s[...] + jnp.dot(pb, e, preferred_element_type=jnp.float32)
        if store_p:  # the block the backward reads instead of recomputing the logits, and its running max
            p_ref[...] = pb
            lane = lax.broadcasted_iota(jnp.int32, mb_ref.shape, 1)
            mb_ref[...] = jnp.where(lane == j, m_new, jnp.where(j == 0, 0.0, mb_ref[...]))

    @pl.when(j == pl.num_programs(1) - 1)
    def _():
        lse_ref[...] = m_s[...] + jnp.log(l_s[...])
        tl_ref[...] = t_s[...]
        mx_ref[...] = m_s[...]
        mn_ref[...] = mn_s[...]
        if with_dx:
            dx_ref[...] = acc_s[...] / l_s[...]


def _bwd_kernel(e_ref, x_ref, lse_ref, g_ref, tgt_ref, de_ref, acc_s, *, vb):
    v, t = pl.program_id(0), pl.program_id(1)

    @pl.when(t == 0)
    def _():
        acc_s[...] = jnp.zeros(acc_s.shape, jnp.float32)

    x = x_ref[...]
    s_t = lax.dot_general(e_ref[...], x, NT, preferred_element_type=jnp.float32)  # [vb, tb]
    p = jnp.exp(s_t - lse_ref[...])  # lse, g, targets: [1, tb]
    row = v * vb + lax.broadcasted_iota(jnp.int32, s_t.shape, 0)
    d = g_ref[...] * (p - (row == tgt_ref[...]).astype(jnp.float32))
    acc_s[...] += jnp.dot(d.astype(x.dtype), x, preferred_element_type=jnp.float32)  # [vb, D]

    @pl.when(t == pl.num_programs(1) - 1)
    def _():
        de_ref[...] = acc_s[...]


def _bwd_p_kernel(p_ref, x_ref, cf_ref, de_ref, acc_s, *, nvb):
    """dE block v += (p~ block * g exp(m_v - lse))^T x over the token blocks: one matmul, no logits recompute."""
    v, t = pl.program_id(0), pl.program_id(1)

    @pl.when(t == 0)
    def _():
        acc_s[...] = jnp.zeros(acc_s.shape, jnp.float32)

    x = x_ref[...]
    lane = lax.broadcasted_iota(jnp.int32, cf_ref.shape, 1)
    cf = jnp.sum(jnp.where(lane == v, cf_ref[...], 0.0), axis=1, keepdims=True)  # [tb, 1]
    d = (p_ref[...].astype(jnp.float32) * cf).astype(x.dtype)  # [tb, vb]
    acc_s[...] += lax.dot_general(d, x, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)  # [vb, D]

    @pl.when(t == pl.num_programs(1) - 1)
    def _():
        de_ref[...] = acc_s[...]


def _params(sem):
    return pltpu.CompilerParams(dimension_semantics=sem, vmem_limit_bytes=VMEM_LIMIT)


def _forward(x, e, targets, *, vocab, tb, vb, with_dx, interpret, store_p=False):
    """x [N, D], e [Vp, D] (the vocab rows, padded to a multiple of vb), targets [N] -> per-token lse, target
    logit, max, min [N] and (with_dx) softmax(x e^T) e [N, D] f32."""
    n, d = x.shape
    vp = e.shape[0]
    col = jax.ShapeDtypeStruct((n, 1), jnp.float32)
    out_shape = [col] * 4 + ([jax.ShapeDtypeStruct((n, d), jnp.float32)] if with_dx else [])
    tok = pl.BlockSpec((tb, 1), lambda i, j: (i, 0))
    out_specs = [tok] * 4 + ([pl.BlockSpec((tb, d), lambda i, j: (i, 0))] if with_dx else [])
    if store_p:  # p~ [N, Vp] in the compute dtype, and the running max of each vocabulary block [N, lanes >= blocks]
        nvb = -(-(vp // vb) // 128) * 128
        out_shape += [jax.ShapeDtypeStruct((n, vp), x.dtype), jax.ShapeDtypeStruct((n, nvb), jnp.float32)]
        out_specs += [pl.BlockSpec((tb, vb), lambda i, j: (i, j)), pl.BlockSpec((tb, nvb), lambda i, j: (i, 0))]
    scratch = [pltpu.VMEM((tb, 1), jnp.float32)] * 4 + ([pltpu.VMEM((tb, d), jnp.float32)] if with_dx else [])
    out = pl.pallas_call(
        functools.partial(_fwd_kernel, vb=vb, vocab=vocab, with_dx=with_dx, store_p=store_p),
        out_shape=out_shape,
        grid=(n // tb, vp // vb),
        in_specs=[pl.BlockSpec((tb, d), lambda i, j: (i, 0)), pl.BlockSpec((vb, d), lambda i, j: (j, 0)), tok],
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=_params(("parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if interpret else False,
    )(x, e, targets.reshape(n, 1))
    return [o[:, 0] for o in out[:4]] + list(out[4:])


def _backward_e(x, e, targets, lse, g, *, tb, vb, interpret):
    n, d = x.shape
    vp = e.shape[0]
    row = pl.BlockSpec((1, tb), lambda v, t: (0, t))
    return pl.pallas_call(
        functools.partial(_bwd_kernel, vb=vb),
        out_shape=jax.ShapeDtypeStruct((vp, d), jnp.float32),
        grid=(vp // vb, n // tb),
        in_specs=[pl.BlockSpec((vb, d), lambda v, t: (v, 0)), pl.BlockSpec((tb, d), lambda v, t: (t, 0)), row, row, row],
        out_specs=pl.BlockSpec((vb, d), lambda v, t: (v, 0)),
        scratch_shapes=[pltpu.VMEM((vb, d), jnp.float32)],
        compiler_params=_params(("parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if interpret else False,
    )(e, x, lse.reshape(1, n), g.reshape(1, n), targets.reshape(1, n))


def _backward_e_p(x, ptil, cf, *, vb, tb, vp, interpret):
    """dE [Vp, D] f32 from the stored p~ [N, Vp] and the factors cf [N, lanes] (cf[i, j] = g_i exp(m_ij - lse_i))."""
    n, d = x.shape
    nvb = cf.shape[1]
    return pl.pallas_call(
        functools.partial(_bwd_p_kernel, nvb=nvb),
        out_shape=jax.ShapeDtypeStruct((vp, d), jnp.float32),
        grid=(vp // vb, n // tb),
        in_specs=[pl.BlockSpec((tb, vb), lambda v, t: (t, v)), pl.BlockSpec((tb, d), lambda v, t: (t, 0)),
                  pl.BlockSpec((tb, nvb), lambda v, t: (t, 0))],
        out_specs=pl.BlockSpec((vb, d), lambda v, t: (v, 0)),
        scratch_shapes=[pltpu.VMEM((vb, d), jnp.float32)],
        compiler_params=_params(("parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if interpret else False,
    )(ptil, x, cf)


@functools.lru_cache(maxsize=None)
def _make(vocab: int, tb: int, vb: int, tb_bwd: int, vb_bwd: int, compute_dtype: str, interpret: bool, mesh,
          store_p: bool = False):
    cdt = jnp.dtype(compute_dtype)
    if store_p:
        assert vb_bwd == vb, (vb, vb_bwd)  # the stored blocks and their maxima are the forward's vocabulary blocks

    def per_device(f, in_specs, out_specs):
        if mesh is None:
            return f
        from .sharded_pool import AXIS, _shard_map

        spec = lambda s: P(AXIS) if s else P()  # True: sharded over the tokens
        return _shard_map(f, mesh, tuple(spec(s) for s in in_specs),
                          tuple(spec(s) for s in out_specs) if isinstance(out_specs, tuple) else spec(out_specs))

    def forward(xc, e, targets, with_dx):
        sp = store_p and with_dx
        f = per_device(lambda x, e, t: tuple(_forward(x, e, t, vocab=vocab, tb=tb, vb=vb, with_dx=with_dx,
                                                       interpret=interpret, store_p=sp)),
                       (True, False, True), (True,) * ((5 if with_dx else 4) + (2 if sp else 0)))
        return f(xc, e, targets)

    def backward_p(xc, ptil, mb, lse, tl, targets, g):
        def local(x, ptil, mb, lse, tl, t, g):
            f32 = jnp.float32
            cf = g[:, None] * jnp.exp(mb - lse[:, None])  # [n, lanes]: g_i exp(m_ij - lse_i) for vocabulary block j
            de = _backward_e_p(x, ptil, cf, vb=vb, tb=tb_bwd, vp=ptil.shape[1], interpret=interpret)
            # the target column exactly: take out what the matmul put there (same rounding), put g (p_t - 1) x in
            pt = jnp.take_along_axis(ptil, t[:, None], axis=1)[:, 0].astype(f32)
            cft = jnp.take_along_axis(cf, (t // vb)[:, None], axis=1)[:, 0]
            put = (pt * cft).astype(x.dtype).astype(f32)
            w = g * (jnp.exp(tl - lse) - 1.0) - put
            de = de.at[t].add(w[:, None] * x.astype(f32))
            if mesh is not None:
                from . import sharded_pool

                if not sharded_pool.MANUAL:
                    de = jax.lax.psum(de, sharded_pool.AXIS)
            return de

        return per_device(local, (True,) * 7, False)(xc, ptil, mb, lse, tl, targets, g)

    def backward_e(xc, e, targets, lse, g):
        def local(x, e, t, lse, g):
            de = _backward_e(x, e, t, lse, g, tb=tb_bwd, vb=vb_bwd, interpret=interpret)
            if mesh is not None:
                from . import sharded_pool

                if not sharded_pool.MANUAL:  # inside the trainer's manual region the sum comes once per step
                    de = jax.lax.psum(de, sharded_pool.AXIS)
            return de

        return per_device(local, (True, False, True, True, True), False)(xc, e, targets, lse, g)

    step = max(vb, vb_bwd)
    assert step % vb == 0 and step % vb_bwd == 0, (vb, vb_bwd)

    def prep(x, embedding):
        vp = -(-vocab // step) * step
        e = embedding.astype(cdt)
        if vp != vocab:  # padded rows never win: the forward masks their columns
            e = jnp.pad(e, ((0, vp - vocab), (0, 0)))
        return x.astype(cdt), e

    def stats(lse, tl, mx, mn):
        # loss, whether the target is the argmax (ties: a zero-probability event for float logits), max |logit|
        return lse - tl, (tl >= mx).astype(jnp.float32), jnp.maximum(jnp.abs(mx), jnp.abs(mn))

    @jax.custom_vjp
    def fused(x, embedding, targets):
        xc, e = prep(x, embedding)
        lse, tl, mx, mn = forward(xc, e, targets, False)
        return stats(lse, tl, mx, mn)

    def fwd(x, embedding, targets):
        xc, e = prep(x, embedding)
        lse, tl, mx, mn, dx, *stored = forward(xc, e, targets, True)
        dx = dx - jnp.take(e, targets, axis=0).astype(jnp.float32)  # d loss_i / d x_i
        keep = (tl, *stored) if store_p else ()
        return stats(lse, tl, mx, mn), (xc, e, targets, lse, dx, jnp.zeros((), x.dtype), jnp.zeros((), embedding.dtype),
                                        keep)

    def bwd(res, cts):
        xc, e, targets, lse, dx, x_like, e_like, keep = res
        g = cts[0]  # only the loss is differentiable; the acc / max cotangents are ignored
        if store_p:
            tl, ptil, mb = keep
            de = backward_p(xc, ptil, mb, lse, tl, targets, g)[:vocab]
        else:
            de = backward_e(xc, e, targets, lse, g)[:vocab]
        return (g[:, None] * dx).astype(x_like.dtype), de.astype(e_like.dtype), None

    fused.defvjp(fwd, bwd)
    return fused


@perfdebug.kernel("linear_cross_entropy")
def linear_cross_entropy(x, embedding, targets, *, tb=512, vb=1024, tb_bwd=512, vb_bwd=1024,
                         compute_dtype="bfloat16", interpret=False, mesh=None):
    """Per-token (loss, correct, max |logit|) of logits = x @ embedding.T, without materialising the logits.
    x [..., D], embedding [V, D], targets [...] int. Differentiable in x and embedding through the loss.
    mesh: a data-parallel mesh whose "data" axis shards the leading (token) dimension."""
    lead = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    targets = targets.reshape(-1).astype(jnp.int32)
    n = x.shape[0]
    from . import sharded_pool

    if mesh is not None and not sharded_pool.MANUAL:  # each device's tokens are its own blocks (no padding across the shards): smaller blocks
        per = n // mesh.shape["data"]  # when a device has fewer tokens than a block
        tb, tb_bwd = min(tb, per), min(tb_bwd, per)
        assert n % mesh.shape["data"] == 0 and per % max(tb, tb_bwd) == 0, (n, mesh.shape["data"], tb, tb_bwd)
    elif sharded_pool.MANUAL:  # x is already this device's tokens
        tb, tb_bwd = min(tb, n), min(tb_bwd, n)
    tb_all = max(tb, tb_bwd)
    pad = -n % tb_all
    if pad:  # padding tokens: their loss is sliced off, so they get a zero cotangent
        x = jnp.pad(x, ((0, pad), (0, 0)))
        targets = jnp.pad(targets, (0, pad))
    store_p = os.environ.get("MEMPOOL_CE_STORE_P", "0") == "1"
    if store_p:
        vb_bwd = vb
    f = _make(embedding.shape[0], tb, vb, tb_bwd, vb_bwd, compute_dtype, interpret, mesh, store_p)
    out = f(x, embedding, targets)
    return tuple(o[:n].reshape(lead) for o in out)
