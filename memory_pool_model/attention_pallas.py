"""Fused causal attention for short sequences on TPU (Pallas).

At the 256-token context of the 368M model, XLA's attention is bound by
memory traffic, not FLOPs: its backward makes several passes over the
[batch, heads, T, T] scores (float32 softmax gradient, causal-mask select),
200 MB per layer at 64 sequences per chip. Splash attention avoids that but
is slower here: with 64-dim heads every per-head matmul fills half of the
128-lane MXU, and it needs [B, H, T, d] transposes.

Here one kernel invocation handles one sequence and a pair of heads, i.e. a
lane-dense [T, 128] block of the [B, T, H * d] projections (no transposes);
each head's matmuls run on the whole block with the other head's lanes
zeroed.
Scores stay in VMEM. Queries go in blocks of 128 rows, and each block only
scores the keys up to its own last position (causal: at T = 256 a quarter
of the [T, T] scores is never computed). The backward recomputes the softmax
instead of storing it. Scores and softmax are float32; probabilities enter
the matmuls as the input dtype.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import perfdebug

LANES = 128
BLOCK = 128  # query rows per block, and key chunk size
MAX_LEN = 512  # every key of a sequence stays in VMEM
VMEM_LIMIT = 64 * 2**20


def supported(seq_len: int, num_heads: int, head_dim: int) -> bool:
    return (seq_len % BLOCK == 0 and seq_len <= MAX_LEN and LANES % head_dim == 0
            and num_heads % (LANES // head_dim) == 0)


def _dot(a, b, contract):
    return jax.lax.dot_general(a, b, (contract, ((), ())), preferred_element_type=jnp.float32)


def _block_probs(q, k, r):
    """Unnormalised causal softmax of query block r against keys [0, (r + 1) * BLOCK):
    (e [BLOCK, n], 1 / row sum [BLOCK, 1]), float32. q may hold several heads'
    lanes with all but one zeroed: the other heads then add nothing to q k^T."""
    s = _dot(q, k, ((1,), (1,)))
    n = s.shape[1]
    row = jax.lax.broadcasted_iota(jnp.int32, (BLOCK, n), 0) + r * BLOCK
    col = jax.lax.broadcasted_iota(jnp.int32, (BLOCK, n), 1)
    s = jnp.where(col <= row, s, jnp.finfo(jnp.float32).min)
    e = jnp.exp(s - jnp.max(s, axis=1, keepdims=True))
    return e, 1.0 / jnp.sum(e, axis=1, keepdims=True)


def _head_masks(d, dtype):
    """[1, LANES] masks selecting each head's lanes of a block. Every matmul
    runs on full 128-lane blocks with the other heads' lanes zeroed, instead
    of on 64-lane slices (which Mosaic relayouts for every matmul and store)."""
    lane = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1) // d
    return [(lane == j).astype(dtype) for j in range(LANES // d)]


def _fwd_kernel(q_ref, k_ref, v_ref, o_ref, *, d):
    T = q_ref.shape[1]
    masks = _head_masks(d, q_ref.dtype)
    for r in range(T // BLOCK):
        rows, keys = slice(r * BLOCK, (r + 1) * BLOCK), slice(0, (r + 1) * BLOCK)
        q, k, v = q_ref[0, rows, :], k_ref[0, keys, :], v_ref[0, keys, :]
        o = jnp.zeros((BLOCK, LANES), jnp.float32)
        for m in masks:
            e, inv = _block_probs(q * m, k, r)
            # normalise the [BLOCK, LANES] output, not the [BLOCK, n] probabilities
            o = o + _dot(e.astype(v.dtype), v * m, ((1,), (0,))) * inv
        o_ref[0, rows, :] = o.astype(o_ref.dtype)


def _bwd_kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref, *, d):
    T = q_ref.shape[1]
    nb = T // BLOCK
    masks = _head_masks(d, q_ref.dtype)
    dk = [jnp.zeros((BLOCK, LANES), jnp.float32) for _ in range(nb)]
    dv = [jnp.zeros((BLOCK, LANES), jnp.float32) for _ in range(nb)]
    for r in range(nb):
        rows, keys = slice(r * BLOCK, (r + 1) * BLOCK), slice(0, (r + 1) * BLOCK)
        q, do = q_ref[0, rows, :], do_ref[0, rows, :]
        k, v = k_ref[0, keys, :], v_ref[0, keys, :]
        dq = jnp.zeros((BLOCK, LANES), jnp.float32)
        for m in masks:
            qm, dom = q * m, do * m
            e, inv = _block_probs(qm, k, r)
            p = e * inv
            dp = _dot(dom, v, ((1,), (1,)))
            # delta_i = sum_j p_ij dp_ij  (= do_i . o_i, without storing o)
            ds = (p * (dp - jnp.sum(p * dp, axis=1, keepdims=True))).astype(q.dtype)
            pc = p.astype(do.dtype)
            dq = dq + _dot(ds, k * m, ((1,), (0,)))
            for c in range(r + 1):
                chunk = slice(c * BLOCK, (c + 1) * BLOCK)
                dk[c] = dk[c] + _dot(ds[:, chunk], qm, ((0,), (0,)))
                dv[c] = dv[c] + _dot(pc[:, chunk], dom, ((0,), (0,)))
        dq_ref[0, rows, :] = dq.astype(dq_ref.dtype)
    for c in range(nb):
        chunk = slice(c * BLOCK, (c + 1) * BLOCK)
        dk_ref[0, chunk, :] = dk[c].astype(dk_ref.dtype)
        dv_ref[0, chunk, :] = dv[c].astype(dv_ref.dtype)


def _call(kernel, n_out, args, d, interpret):
    B, T, HD = args[0].shape
    spec = pl.BlockSpec(block_shape=(1, T, LANES), index_map=lambda b, g: (b, 0, g))
    out = jax.ShapeDtypeStruct((B, T, HD), args[0].dtype)
    return pl.pallas_call(
        functools.partial(kernel, d=d),
        grid=(B, HD // LANES),
        in_specs=[spec] * len(args),
        out_specs=[spec] * n_out,
        out_shape=[out] * n_out,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"),
                                             vmem_limit_bytes=VMEM_LIMIT),
        interpret=interpret,
    )(*args)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _attention(q, k, v, d, interpret):
    """q (already scaled), k, v: [B, T, H * d] -> [B, T, H * d]."""
    return _call(_fwd_kernel, 1, (q, k, v), d, interpret)[0]


def _vjp_fwd(q, k, v, d, interpret):
    return _attention(q, k, v, d, interpret), (q, k, v)


def _vjp_bwd(d, interpret, res, do):
    q, k, v = res
    return tuple(_call(_bwd_kernel, 3, (q, k, v, do.astype(q.dtype)), d, interpret))


_attention.defvjp(_vjp_fwd, _vjp_bwd)


@perfdebug.kernel("causal_attention_flat")
def causal_attention_flat(q: jax.Array, k: jax.Array, v: jax.Array, head_dim: int, dp_mesh: str = "",
                          interpret: bool = False):
    """Causal attention of already-scaled q and k, v [B, T, H * head_dim] (heads
    side by side) -> [B, T, H * head_dim]. dp_mesh: a registered data-parallel
    mesh whose data axis shards the batch; the kernel then runs per device (XLA
    cannot partition a Pallas call)."""
    if not dp_mesh:
        return _attention(q, k, v, head_dim, interpret)
    from . import sharded_pool

    mesh = sharded_pool.get(dp_mesh)[0]
    P = jax.sharding.PartitionSpec
    # a batch that does not split over the devices (the trainer's
    # one-sequence init) runs whole on each device
    spec = P(sharded_pool.AXIS) if q.shape[0] % mesh.shape[sharded_pool.AXIS] == 0 else P()
    f = lambda q, k, v: _attention(q, k, v, head_dim, interpret)
    return sharded_pool._shard_map(f, mesh, (spec, spec, spec), spec)(q, k, v)


@perfdebug.kernel("causal_attention")
def causal_attention(q: jax.Array, k: jax.Array, v: jax.Array, dp_mesh: str = "", interpret: bool = False):
    """causal_attention_flat on [B, T, H, d] arrays."""
    B, T, H, d = q.shape
    flat = lambda x: x.reshape(B, T, H * d)
    return causal_attention_flat(flat(q), flat(k), flat(v), d, dp_mesh, interpret).reshape(B, T, H, d)
