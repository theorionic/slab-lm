"""Fused slab router for TPU (slab_pool.SlabTable): logits = h @ W, top-k slabs, balance statistics.

The XLA router writes the [tokens, S] float32 logits to HBM (256 MB per layer at 16k tokens x 4,096 slabs per
chip) and then passes over them several times: + bias and approx_max_k, the masked pick of the clean logits
(_pick: a [tokens, k, S] select-and-sum), the softmax for the balance loss, and in the backward a dense
[tokens, S] logit gradient that two more matmuls read. This kernel keeps a block of tokens' logits in VMEM and
writes only:

  ids     [n, k]  int32  top-k slabs of logits + bias (bias: selection only, no gradient)
  picked  [n, k]  f32    the clean logits at those slabs (differentiable)
  p_sum   [S]     f32    sum over tokens of softmax(logits) (differentiable; the balance loss's mean probability)
  lse     [n, 1]  f32    per-token log-sum-exp (saved for the backward)

The backward recomputes the logits block by block, forms d logits = (pick gradients at ids) + softmax(logits) *
(g_p - <softmax, g_p>), and returns dh = d logits @ W^T and dW = h^T @ d logits (dW summed in VMEM across blocks).
Matmuls take bf16 operands with float32 accumulation, as XLA's default-precision float32 dot does on TPU.

Selection uses packed int32 keys (router_pallas._topk_packed): the order-preserving bits of logits + bias with
the low 12 bits replaced by the slab index, so one max per round gives value and index (S <= 4,096). Picks can
differ from an exact top-k only between scores that agree to ~2^-11 (approx_max_k already allows more). The picked
logits are exact (read back from the float32 logits at the picked slab).

MEMPOOL_SLAB_FUSED_ROUTER=0 turns it off (the XLA router in model.py / SlabTable).
"""

from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import perfdebug
from .router_pallas import _LOW, _INT_MIN, _sortable

TM_FWD = int(os.environ.get("MEMPOOL_SLAB_ROUTER_TM_FWD", "128"))
TM_BWD = int(os.environ.get("MEMPOOL_SLAB_ROUTER_TM_BWD", "256"))
VMEM_LIMIT = 100 * 2**20
_NT = (((1,), (1,)), ((), ()))  # a @ b.T
_TN = (((0,), (0,)), ((), ()))  # a.T @ b


def enabled() -> bool:
    return jax.default_backend() == "tpu" and os.environ.get("MEMPOOL_SLAB_FUSED_ROUTER", "1") == "1"


def supported(S: int, k: int, d: int) -> bool:
    return S % 128 == 0 and S <= _LOW + 1 and k <= 32 and d % 128 == 0


def _fwd_kernel(h_ref, w_ref, b_ref, ids_ref, picked_ref, lse_ref, p_ref, *, k, m_valid):
    tm, S = h_ref.shape[0], w_ref.shape[1]
    logits = jnp.dot(h_ref[...], w_ref[...], preferred_element_type=jnp.float32)  # [tm, S]
    col = jax.lax.broadcasted_iota(jnp.int32, (tm, S), 1)
    row = jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0) + pl.program_id(0) * tm

    @pl.when(pl.program_id(0) == 0)
    def _():
        p_ref[...] = jnp.zeros_like(p_ref)

    # top-k of logits + bias: k rounds of one max over packed keys; each round also reads the exact clean logit
    key = (_sortable(logits + b_ref[...]) & ~_LOW) | (_LOW - col)
    out_col = jax.lax.broadcasted_iota(jnp.int32, (tm, k), 1)
    ids = jnp.zeros((tm, k), jnp.int32)
    picked = jnp.zeros((tm, k), jnp.float32)
    for j in range(k):
        m = jnp.max(key, axis=1, keepdims=True)
        hit = key == m
        v = jnp.sum(jnp.where(hit, logits, 0.0), axis=1, keepdims=True)
        ids = jnp.where(out_col == j, _LOW - (m & _LOW), ids)
        picked = jnp.where(out_col == j, v, picked)
        key = jnp.where(hit, _INT_MIN, key)
    ids_ref[...] = ids
    picked_ref[...] = picked

    mx = jnp.max(logits, axis=1, keepdims=True)
    e = jnp.exp(logits - mx)
    e_sum = jnp.sum(e, axis=1, keepdims=True)
    valid = (row < m_valid).astype(jnp.float32)  # padding rows add nothing to p_sum
    p_ref[...] += jnp.sum(e * (valid / e_sum), axis=0, keepdims=True)
    lse_ref[...] = mx + jnp.log(e_sum)


def _bwd_kernel(h_ref, w_ref, ids_ref, gpk_ref, lse_ref, gp_ref, dh_ref, dw_ref, *, k, m_valid):
    tm, S = h_ref.shape[0], w_ref.shape[1]
    h, w = h_ref[...], w_ref[...]
    logits = jnp.dot(h, w, preferred_element_type=jnp.float32)
    col = jax.lax.broadcasted_iota(jnp.int32, (tm, S), 1)
    row = jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0) + pl.program_id(0) * tm
    valid = (row < m_valid).astype(jnp.float32)

    @pl.when(pl.program_id(0) == 0)  # dW's block stays in VMEM across the grid (same block index every step)
    def _():
        dw_ref[...] = jnp.zeros_like(dw_ref)

    s = jnp.exp(logits - lse_ref[...])  # softmax, without its reductions
    gp = gp_ref[...]  # [1, S]
    dlog = s * (gp - jnp.sum(s * gp, axis=1, keepdims=True)) * valid
    ids, gpk = ids_ref[...], gpk_ref[...]
    for j in range(k):  # a token's picks are distinct slabs
        dlog = dlog + jnp.where(col == ids[:, j:j + 1], gpk[:, j:j + 1], 0.0)
    db = dlog.astype(jnp.bfloat16)
    dh_ref[...] = jax.lax.dot_general(db, w, _NT, preferred_element_type=jnp.float32).astype(dh_ref.dtype)
    dw_ref[...] += jax.lax.dot_general(h, db, _TN, preferred_element_type=jnp.float32)


def _pad(x, m_pad):
    return x if x.shape[0] == m_pad else jnp.pad(x, [(0, m_pad - x.shape[0])] + [(0, 0)] * (x.ndim - 1))


def _forward(h, w, bias, k):
    """h [n, d] bf16, w [d, S] bf16, bias [S] f32 -> (ids, picked, p_sum [S]), lse [n, 1]."""
    n, d = h.shape
    S = w.shape[1]
    tm = min(TM_FWD, -(-n // 8) * 8)
    m_pad = -(-n // tm) * tm
    nb = m_pad // tm
    rows = lambda c: pl.BlockSpec((tm, c), lambda i: (i, 0))
    whole = lambda a, b: pl.BlockSpec((a, b), lambda i: (0, 0))
    ids, picked, lse, p = pl.pallas_call(
        functools.partial(_fwd_kernel, k=k, m_valid=n),
        grid=(nb,),
        in_specs=[rows(d), whole(d, S), whole(1, S)],
        out_specs=[rows(k), rows(k), rows(1), whole(1, S)],
        out_shape=[jax.ShapeDtypeStruct((m_pad, k), jnp.int32), jax.ShapeDtypeStruct((m_pad, k), jnp.float32),
                   jax.ShapeDtypeStruct((m_pad, 1), jnp.float32), jax.ShapeDtypeStruct((1, S), jnp.float32)],
        # "arbitrary": p_sum accumulates across the grid
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=VMEM_LIMIT),
    )(_pad(h, m_pad), w, bias.reshape(1, S).astype(jnp.float32))
    return (ids[:n], picked[:n], p[0]), lse[:n]


def _backward(h, w, ids, lse, g_picked, g_p, k):
    n, d = h.shape
    S = w.shape[1]
    tm = min(TM_BWD, -(-n // 8) * 8)
    m_pad = -(-n // tm) * tm
    nb = m_pad // tm
    rows = lambda c: pl.BlockSpec((tm, c), lambda i: (i, 0))
    whole = lambda a, b: pl.BlockSpec((a, b), lambda i: (0, 0))
    dh, dw = pl.pallas_call(
        functools.partial(_bwd_kernel, k=k, m_valid=n),
        grid=(nb,),
        in_specs=[rows(d), whole(d, S), rows(k), rows(k), rows(1), whole(1, S)],
        out_specs=[rows(d), whole(d, S)],
        out_shape=[jax.ShapeDtypeStruct((m_pad, d), jnp.float32), jax.ShapeDtypeStruct((d, S), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=VMEM_LIMIT),
    )(_pad(h, m_pad), w, _pad(ids, m_pad), _pad(g_picked.astype(jnp.float32), m_pad), _pad(lse, m_pad),
      g_p.reshape(1, S).astype(jnp.float32))
    return dh[:n], dw


def _dp(mesh_name):
    from . import sharded_pool

    return sharded_pool.get(mesh_name)[0], sharded_pool


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def slab_route(h, w, bias, k, mesh=""):
    """h [n, d] (tokens; sharded over `mesh`'s data axis when given), w [d, S] router weight, bias [S] (selection
    only) -> ids [n, k] int32, picked [n, k] float32 clean logits at ids, p_sum [S] float32 (summed over all
    tokens, every device). See the module docstring."""
    return _route_fwd(h, w, bias, k, mesh)[0]


def _route_fwd(h, w, bias, k, mesh):
    hb, wb = h.astype(jnp.bfloat16), w.astype(jnp.bfloat16)
    if mesh:
        m, sp = _dp(mesh)
        ax = sp.AXIS

        def local(h, w, b):
            (ids, picked, p), lse = _forward(h, w, b, k)
            return ids, picked, p[None], lse

        ids, picked, p, lse = sp._shard_map(local, m, (P(ax, None), P(), P()),
                                            (P(ax, None), P(ax, None), P(ax), P(ax, None)))(hb, wb, bias)
        p = p.sum(0)
    else:
        (ids, picked, p), lse = _forward(hb, wb, bias, k)
    return (ids, picked, p), (hb, wb, ids, lse, jnp.zeros((0,), h.dtype), jnp.zeros((0,), w.dtype))


def _route_bwd(k, mesh, res, cot):
    hb, wb, ids, lse, h_like, w_like = res
    _, g_picked, g_p = cot
    g_picked, g_p = jnp.asarray(g_picked, jnp.float32), jnp.asarray(g_p, jnp.float32)
    if mesh:
        m, sp = _dp(mesh)
        ax = sp.AXIS

        def local(h, w, ids, lse, gpk, gp):
            dh, dw = _backward(h, w, ids, lse, gpk, gp, k)
            return dh, dw[None]

        dh, dw = sp._shard_map(local, m, (P(ax, None), P(), P(ax, None), P(ax, None), P(ax, None), P()),
                               (P(ax, None), P(ax, None, None)))(hb, wb, ids, lse, g_picked, g_p)
        dw = dw.sum(0)
    else:
        dh, dw = _backward(hb, wb, ids, lse, g_picked, g_p, k)
    return dh.astype(h_like.dtype), dw.astype(w_like.dtype), None


slab_route.defvjp(_route_fwd, _route_bwd)
slab_route = perfdebug.kernel("slab_route")(slab_route)


def slab_route_xla(h, w, bias, k):
    """Reference: the same outputs from XLA ops (exact top-k of logits + bias)."""
    logits = jnp.dot(h.astype(jnp.bfloat16), w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    _, ids = jax.lax.top_k(logits + jax.lax.stop_gradient(bias), k)
    picked = jnp.take_along_axis(logits, ids, axis=1)
    return ids, picked, jax.nn.softmax(logits, -1).sum(0)
