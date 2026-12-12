"""Fused stage-1 router (sub-key scoring + top-k + balance statistics) for TPU.

The XLA router materialises the [tokens, 2*heads, n_sub_keys] score tensor
in HBM and makes ~8 memory-bound passes over it per layer (scale, noise,
top-k, one-hot gather of clean scores, membership, softmax statistics) plus
their gradients. This kernel keeps a block of rows in VMEM, computes the
scores on the MXU and writes only what the rest of the router needs:

  sub_idx     [G, M, k]  top-k sub-keys of the noisy scores
  sub_scores  [G, M, k]  clean scores at those sub-keys (differentiable)
  sel_vals    [G, M, k]  noisy scores at those sub-keys (selection only)
  member      [G, n]     how many rows have each sub-key in their top-k
                         (clean top-k when `clean` is set, else the noisy one)
  p_sum       [G, n]     sum over rows of softmax(scores) (differentiable)
  agree       []         noisy picks that are also in the clean top-k

Status: exact selection (same picks as XLA; clean scores within float
rounding, gradients within 1e-6), with the Gumbel noise generated in the
kernel from a counter hash (router_noise() gives the same noise as an array).
Per layer, forward + backward at 8,192 tokens x 8 codebooks x 512 sub-keys
on v5e: 6.7 ms at top-16 and 3.7 ms at top-8. On the small d512 x 6 pool a
training step was not faster than with the XLA router and the Pallas top-k
(54.1 vs 53.3 ms at top-8, 84.9 vs 78.3 ms at top-16), but on the 368M model
(d768 x 12, 1,024 sub-keys, 4 heads x top-8, 64 x 256 tokens per v5e chip)
it is: 177.4 vs 201.3 ms per step, the router's share going from ~50 to ~25
ms. So it is on by default on TPU (MEMPOOL_FUSED_ROUTER=0 turns it off), also
under data parallelism, where it runs per device.

The forward is bound by the elementwise passes over the [rows, n] scores. A
selection round over packed int32 keys (value bits + index, _topk_packed) is
one max-reduction instead of two (max, then the lowest index at the max).

The backward kernel recomputes the scores in VMEM and takes the softmax
normalizer (log-sum-exp per row) from the forward. Gradients flow to q, keys
and the temperature through sub_scores, and to q and keys (not the
temperature, like the XLA path) through p_sum. The key and temperature
gradients, like the forward's row-summed statistics, accumulate in VMEM
across the row blocks.

v5e, 8 codebooks x 16,384 rows x 4,096 sub-keys (the 16.8M-slot pool per
chip), top-8, ms per layer (forward / forward + backward):
  per-block key-gradient partials, two-reduction rounds   14.8 / 25.7
  accumulated in VMEM, saved log-sum-exp                   14.5 / 19.2
  + packed-key rounds (default)                            10.8 / 15.5
At 1,024 sub-keys: 4.1 / 6.1 -> 3.6 / 4.9.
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

# Rows (tokens) per block. The forward is fastest with small blocks and the
# backward (whose per-block key-gradient partials are summed afterwards) with
# large ones. v5e, 8 codebooks x 16,384 rows x 1,024 sub-keys, top-8, ms per
# layer (forward / backward): 16 rows 4.7 / 13.1, 32 rows 4.1 / 6.7, 64 rows
# 5.2 / 3.8, 128 rows 6.8 / 2.4, 256 rows 7.8 / 2.0, 512 rows 7.8 / 2.1.
TM_FWD = int(os.environ.get("MEMPOOL_ROUTER_TM_FWD", "32"))
TM_BWD = int(os.environ.get("MEMPOOL_ROUTER_TM_BWD", "256"))
VMEM_LIMIT = 96 * 2**20  # v5e has 128 MiB of VMEM; the default scoped limit is 16 MiB
# Top-k by one max-reduction per round over packed keys (_topk_packed) instead
# of two (max, then the lowest index at the max). 0: the exact two-reduction
# rounds.
PACKED = os.environ.get("MEMPOOL_ROUTER_PACKED", "1") == "1"


def supported(n: int, k: int, m: int) -> bool:
    # n need not be lane-aligned: the sub-keys are padded to a multiple of 128 and the padding masked out
    return n <= 4096 and k <= 32 and m % 8 == 0


_GOLD = 0x9E3779B9


def _hash_u32(x):
    """lowbias32 integer hash (uint32 -> uint32)."""
    x = x ^ (x >> 16)
    x = x * jnp.uint32(0x7FEB352D)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(0x846CA68B)
    return x ^ (x >> 16)


def _gumbel_from(seed_u32, g, row, col, n):
    """Gumbel(0, 1) noise for (codebook g, row, col) from a counter hash.
    row / col: int32 arrays that broadcast; seed_u32: uint32 scalar."""
    ctr = (row.astype(jnp.uint32) * jnp.uint32(n) + col.astype(jnp.uint32))
    x = _hash_u32(ctr ^ (seed_u32 + jnp.uint32((g + 1) * _GOLD & 0xFFFFFFFF)))
    x = _hash_u32(x + seed_u32)
    # 23 bits: every (x + 0.5) is exact in float32, so u < 1 (with 24 bits the
    # top value rounds to 1.0 and the noise becomes infinite)
    u = ((x >> 9).astype(jnp.int32).astype(jnp.float32) + 0.5) * (1.0 / (1 << 23))
    return -jnp.log(-jnp.log(u))


def router_noise(seed, G, M, n):
    """The kernel's noise as a [G, M, n] array (for tests and reference)."""
    s = jnp.asarray(seed).astype(jnp.uint32).reshape(())
    row = jnp.arange(M, dtype=jnp.int32)[:, None]
    col = jnp.arange(n, dtype=jnp.int32)[None, :]
    return jnp.stack([_gumbel_from(s, g, row, col, n) for g in range(G)])


def _topk_rounds(x, k, col, n):
    """k rounds of (max, lowest index at the max, mask out): [tm, n] -> vals, idx [tm, k]."""
    out_col = jax.lax.broadcasted_iota(jnp.int32, (x.shape[0], k), 1)
    vals = jnp.zeros((x.shape[0], k), jnp.float32)
    idxs = jnp.zeros((x.shape[0], k), jnp.int32)
    for j in range(k):
        m = jnp.max(x, axis=1, keepdims=True)
        i = jnp.min(jnp.where(x == m, col, n), axis=1, keepdims=True)
        vals = jnp.where(out_col == j, m, vals)
        idxs = jnp.where(out_col == j, i, idxs)
        x = jnp.where(col == i, -jnp.inf, x)
    return vals, idxs


_LOW = (1 << 12) - 1  # n <= 4,096: a sub-key index fits in the low 12 bits of a packed key
_INT_MIN = -(2**31)


def _sortable(x):
    """float32 -> int32 in the same order (finite x)."""
    b = jax.lax.bitcast_convert_type(x, jnp.int32)
    return b ^ ((b >> 31) & 0x7FFFFFFF)


def _unsortable(o):
    return jax.lax.bitcast_convert_type(o ^ ((o >> 31) & 0x7FFFFFFF), jnp.float32)


def _topk_packed(x, k, col):
    """k rounds of one max over packed int32 keys: the order-preserving bits of
    x with the low 12 bits replaced by 4,095 - col, so the max gives the value
    and, among equal kept bits, the lowest index. [tm, n] -> vals, idx [tm, k]
    and the [tm, n] mask of the picks. The values keep 12 significant bits
    (relative error <= 2^-12, finer than bfloat16); the picks differ from an
    exact top-k only between scores that agree to ~2^-11."""
    key = (_sortable(x) & ~_LOW) | (_LOW - col)
    out_col = jax.lax.broadcasted_iota(jnp.int32, (x.shape[0], k), 1)
    top = jnp.zeros((x.shape[0], k), jnp.int32)
    for j in range(k):
        m = jnp.max(key, axis=1, keepdims=True)
        top = jnp.where(out_col == j, m, top)
        key = jnp.where(key == m, _INT_MIN, key)
    # the middle of the values that share the kept bits
    vals = _unsortable((top & ~_LOW) | ((_LOW + 1) // 2))
    return vals, _LOW - (top & _LOW), key == _INT_MIN


def _kth_largest(x, k, m=None):
    """k-th largest per row: k rounds of max, masking every entry equal to the
    max (no index search; exact unless values tie exactly). m: the row max,
    if already known."""
    for _ in range(k - 1):
        m = jnp.max(x, axis=1, keepdims=True) if m is None else m
        x = jnp.where(x == m, -jnp.inf, x)
        m = None
    return jnp.max(x, axis=1, keepdims=True)


def _fwd_kernel(t_ref, seed_ref, scale_ref, q_ref, k_ref, idx_ref, sub_ref, sel_ref, lse_ref, mem_ref, p_ref,
                agr_ref, *, k, clean, noisy, m_valid, n_valid):
    g_count = q_ref.shape[0]
    tm = q_ref.shape[1]
    n = k_ref.shape[1]  # n_valid sub-keys padded to a multiple of 128
    t = t_ref[0]
    seed = seed_ref[0].astype(jnp.uint32)
    scale = scale_ref[0]
    col = jax.lax.broadcasted_iota(jnp.int32, (tm, n), 1)
    row = jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0) + pl.program_id(0) * tm
    valid = (row < m_valid).astype(jnp.float32)  # padding rows add nothing to the statistics

    # the statistics summed over rows stay in VMEM across the row blocks
    @pl.when(pl.program_id(0) == 0)
    def _():
        mem_ref[...] = jnp.zeros_like(mem_ref)
        p_ref[...] = jnp.zeros_like(p_ref)
        agr_ref[...] = jnp.zeros_like(agr_ref)

    agree = jnp.zeros((1, 1), jnp.float32)
    for g in range(g_count):
        cos = jax.lax.dot_general(q_ref[g], k_ref[g], (((1,), (1,)), ((), ())),
                                  preferred_element_type=jnp.float32)  # [tm, n]
        scores = cos * t
        if n_valid < n:  # padded sub-keys: never picked, no softmax mass
            scores = jnp.where(col < n_valid, scores, -jnp.inf)
        mx = jnp.max(scores, axis=1, keepdims=True)
        if noisy:
            # noise indexed with the unpadded width: the same noise as router_noise(seed, G, M, n_valid)
            sel = scores + scale * _gumbel_from(seed, g, row, col, n_valid)
        else:
            sel = scores
        if PACKED:
            sel_vals, idx, picked = _topk_packed(sel, k, col)
        else:
            sel_vals, idx = _topk_rounds(sel, k, col, n)
            picked = sel >= sel_vals[:, k - 1:k]
        # clean score at each pick: the noisy value minus the recomputed noise
        # (elementwise, no reduction over the n sub-keys)
        sub = sel_vals - scale * _gumbel_from(seed, g, row, idx, n_valid) if noisy else sel_vals
        if clean and noisy:
            kth = _kth_largest(scores, k, mx)
            member = scores >= kth
            agree = agree + jnp.sum((sub >= kth).astype(jnp.float32) * valid, keepdims=True)
        else:
            member = picked
        mem_ref[0, g:g + 1, :] += jnp.sum(jnp.where(member, valid, 0.0), axis=0, keepdims=True)
        e = jnp.exp(scores - mx)
        e_sum = jnp.sum(e, axis=1, keepdims=True)
        p_ref[0, g:g + 1, :] += jnp.sum(e * (valid / e_sum), axis=0, keepdims=True)
        lse_ref[g] = mx + jnp.log(e_sum)  # the backward's softmax without its reductions
        idx_ref[g] = idx
        sub_ref[g] = sub
        sel_ref[g] = sel_vals
    agr_ref[0] += agree


def _bwd_kernel(t_ref, q_ref, k_ref, idx_ref, gsub_ref, lse_ref, gp_ref, dq_ref, dk_ref, dt_ref, *, k, m_valid,
                n_valid):
    g_count = q_ref.shape[0]
    tm = q_ref.shape[1]
    n = k_ref.shape[1]
    t = t_ref[0]
    col = jax.lax.broadcasted_iota(jnp.int32, (tm, n), 1)
    row = jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0) + pl.program_id(0) * tm
    valid = (row < m_valid).astype(jnp.float32)

    # the key and temperature gradients are summed over the row blocks in VMEM
    @pl.when(pl.program_id(0) == 0)
    def _():
        dk_ref[...] = jnp.zeros_like(dk_ref)
        dt_ref[...] = jnp.zeros_like(dt_ref)

    dt = jnp.zeros((1, 1), jnp.float32)
    for g in range(g_count):
        qg, kg = q_ref[g], k_ref[g]
        cos = jax.lax.dot_general(qg, kg, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        # d sub_scores -> d scores at the picked sub-keys (a row's picks are distinct)
        idx, gs = idx_ref[g], gsub_ref[g]
        dsel = jnp.where(col == idx[:, 0:1], gs[:, 0:1], 0.0)
        for j in range(1, k):
            dsel = jnp.where(col == idx[:, j:j + 1], gs[:, j:j + 1], dsel)
        # d p_sum -> d scores through the softmax (temperature not differentiated)
        s = jnp.exp(cos * t - lse_ref[g])
        if n_valid < n:
            s = jnp.where(col < n_valid, s, 0.0)
        gp = gp_ref[g:g + 1, :]  # [1, n]
        dp = s * (gp - jnp.sum(s * gp, axis=1, keepdims=True)) * valid
        dt = dt + jnp.sum(cos * dsel, keepdims=True)
        dcos = t * (dsel + dp)
        dq_ref[g] = jax.lax.dot_general(dcos, kg, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        dk_ref[g] += jax.lax.dot_general(dcos, qg, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    dt_ref[0] += dt


def _pad_rows(x, m_pad, axis):
    pad = m_pad - x.shape[axis]
    if pad == 0:
        return x
    widths = [(0, 0)] * x.ndim
    widths[axis] = (0, pad)
    return jnp.pad(x, widths)


def _forward(q, keys, t, seed, scale, k, clean, noisy, interpret=False):
    """q [G, M, d], keys [G, n, d], t [] temperature, seed [] int32, scale []
    noise scale (used when noisy). Returns the six outputs of fused_router and
    the per-row log-sum-exp of the scores [G, M, 1] (for the backward)."""
    G, M, d = q.shape
    n_valid = keys.shape[1]
    keys = _pad_rows(keys, -(-n_valid // 128) * 128, 1)  # zero sub-keys, masked in the kernel
    n = keys.shape[1]
    tm = min(TM_FWD, -(-M // 8) * 8)
    m_pad = -(-M // tm) * tm
    nb = m_pad // tm
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    gk = lambda i: (0, i, 0)
    whole = lambda i: (0, 0, 0)
    out = pl.pallas_call(
        functools.partial(_fwd_kernel, k=k, clean=clean, noisy=noisy, m_valid=M, n_valid=n_valid),
        grid=(nb,),
        in_specs=[smem, smem, smem,
                  pl.BlockSpec(block_shape=(G, tm, d), index_map=gk),
                  pl.BlockSpec(block_shape=(G, n, d), index_map=whole)],
        out_specs=[pl.BlockSpec(block_shape=(G, tm, k), index_map=gk),
                   pl.BlockSpec(block_shape=(G, tm, k), index_map=gk),
                   pl.BlockSpec(block_shape=(G, tm, k), index_map=gk),
                   pl.BlockSpec(block_shape=(G, tm, 1), index_map=gk),
                   pl.BlockSpec(block_shape=(1, G, n), index_map=whole),
                   pl.BlockSpec(block_shape=(1, G, n), index_map=whole),
                   pl.BlockSpec(block_shape=(1, 1, 1), index_map=whole)],
        out_shape=[jax.ShapeDtypeStruct((G, m_pad, k), jnp.int32),
                   jax.ShapeDtypeStruct((G, m_pad, k), jnp.float32),
                   jax.ShapeDtypeStruct((G, m_pad, k), jnp.float32),
                   jax.ShapeDtypeStruct((G, m_pad, 1), jnp.float32),
                   jax.ShapeDtypeStruct((1, G, n), jnp.float32),
                   jax.ShapeDtypeStruct((1, G, n), jnp.float32),
                   jax.ShapeDtypeStruct((1, 1, 1), jnp.float32)],
        # "arbitrary": the row-summed statistics accumulate across the grid
        # (v5e has one TensorCore per chip, so nothing is lost)
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=VMEM_LIMIT),
        interpret=interpret,
    )(jnp.reshape(t, (1,)).astype(jnp.float32), jnp.reshape(seed, (1,)).astype(jnp.int32),
      jnp.reshape(scale, (1,)).astype(jnp.float32), _pad_rows(q, m_pad, 1), keys)
    idx, sub, sel, lse, mem, p, agr = out
    return (idx[:, :M], sub[:, :M], sel[:, :M], mem[0, :, :n_valid], p[0, :, :n_valid], agr[0, 0, 0]), lse[:, :M]


def _backward(q, keys, t, idx, lse, g_sub, g_p, k, interpret=False):
    G, M, d = q.shape
    n_valid = keys.shape[1]
    n_pad = -(-n_valid // 128) * 128
    keys, g_p = _pad_rows(keys, n_pad, 1), _pad_rows(g_p, n_pad, 1)
    n = keys.shape[1]
    # [tm, n] float32 temporaries: past 2,048 sub-keys, fewer rows per block (a multiple of 8: a block's
    # second-to-last dimension must be, e.g. 256 * 2048 // 2944 = 178 is not)
    tm = min(max(8, TM_BWD * 2048 // max(n, 2048) // 8 * 8), -(-M // 8) * 8)
    m_pad = -(-M // tm) * tm
    nb = m_pad // tm
    gk = lambda i: (0, i, 0)
    dq, dk, dt = pl.pallas_call(
        functools.partial(_bwd_kernel, k=k, m_valid=M, n_valid=n_valid),
        grid=(nb,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM),
                  pl.BlockSpec(block_shape=(G, tm, d), index_map=gk),
                  pl.BlockSpec(block_shape=(G, n, d), index_map=lambda i: (0, 0, 0)),
                  pl.BlockSpec(block_shape=(G, tm, k), index_map=gk),
                  pl.BlockSpec(block_shape=(G, tm, k), index_map=gk),
                  pl.BlockSpec(block_shape=(G, tm, 1), index_map=gk),
                  pl.BlockSpec(block_shape=(G, n), index_map=lambda i: (0, 0))],
        out_specs=[pl.BlockSpec(block_shape=(G, tm, d), index_map=gk),
                   pl.BlockSpec(block_shape=(G, n, d), index_map=lambda i: (0, 0, 0)),
                   pl.BlockSpec(block_shape=(1, 1, 1), index_map=lambda i: (0, 0, 0))],
        out_shape=[jax.ShapeDtypeStruct((G, m_pad, d), jnp.float32),
                   jax.ShapeDtypeStruct((G, n, d), jnp.float32),
                   jax.ShapeDtypeStruct((1, 1, 1), jnp.float32)],
        # "arbitrary": dk and dt accumulate across the grid in VMEM. Per-block
        # partials summed afterwards cost ~1 GB of writes per layer at 4,096
        # sub-keys and 16,384 rows.
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=VMEM_LIMIT),
        interpret=interpret,
    )(jnp.reshape(t, (1,)).astype(jnp.float32), _pad_rows(q, m_pad, 1), keys,
      _pad_rows(idx, m_pad, 1), _pad_rows(g_sub, m_pad, 1), _pad_rows(lse, m_pad, 1), g_p)
    return dq[:, :M], dk[:, :n_valid], dt[0, 0, 0]


def _per_device(mesh_name):
    from . import sharded_pool

    mesh = sharded_pool.get(mesh_name)[0]
    rows, rep, part = (P(None, sharded_pool.AXIS, None), P(), P(sharded_pool.AXIS))
    return mesh, sharded_pool, rows, rep, part


def _forward_dp(q, keys, t, seed, scale, k, clean, noisy, mesh_name, interpret):
    """_forward with the rows (axis 1 of q) sharded over a data-parallel mesh:
    each device runs the kernel on its rows, and the statistics summed over
    rows (member, p_sum, agree) are added up across devices outside the
    shard_map, so no gradient goes through a collective."""
    mesh, sp, rows, rep, part = _per_device(mesh_name)

    def local(q, keys, t, seed, scale):
        # the kernel numbers rows from 0 on every device: a per-device seed
        # keeps the noise independent across devices
        seed = seed + jax.lax.axis_index(sp.AXIS).astype(jnp.int32) * jnp.int32(0x2545F491)
        (idx, sub, sel, mem, p, agr), lse = _forward(q, keys, t, seed, scale, k, clean, noisy, interpret)
        return idx, sub, sel, mem[None], p[None], agr.reshape(1), lse

    f = sp._shard_map(local, mesh, (rows, rep, rep, rep, rep), (rows, rows, rows, part, part, part, rows))
    idx, sub, sel, mem, p, agr, lse = f(q, keys, jnp.asarray(t, jnp.float32), jnp.asarray(seed, jnp.int32),
                                        jnp.asarray(scale, jnp.float32))
    return (idx, sub, sel, mem.sum(0), p.sum(0), agr.sum()), lse


def _backward_dp(q, keys, t, idx, lse, g_sub, g_p, k, mesh_name, interpret):
    """_backward per device; the key and temperature gradients are summed
    across devices outside the shard_map."""
    mesh, sp, rows, rep, part = _per_device(mesh_name)

    def local(q, keys, t, idx, lse, g_sub, g_p):
        dq, dk, dt = _backward(q, keys, t, idx, lse, g_sub, g_p, k, interpret)
        return dq, dk[None], dt.reshape(1)

    f = sp._shard_map(local, mesh, (rows, rep, rep, rows, rows, rows, rep), (rows, part, part))
    dq, dk, dt = f(q, keys, jnp.asarray(t, jnp.float32), idx, lse, g_sub, g_p)
    return dq, dk.sum(0), dt.sum()


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9))
def fused_router(q, keys, t, seed, scale, k, clean, noisy, mesh="", interpret=False):
    """See the module docstring. q [G, M, d] and keys [G, n, d] unit-norm, t
    the (clamped) temperature; with noisy, selection uses scores + scale *
    Gumbel noise generated in the kernel from `seed` (router_noise() gives the
    same noise as an array). mesh: a registered data-parallel mesh
    (sharded_pool.register) whose data axis shards the M rows; the kernel then
    runs per device (XLA cannot partition a Pallas call), with different noise
    on each device. interpret: Pallas interpret mode (tests off TPU)."""
    return _vjp_fwd(q, keys, t, seed, scale, k, clean, noisy, mesh, interpret)[0]


def _vjp_fwd(q, keys, t, seed, scale, k, clean, noisy, mesh, interpret):
    if mesh:
        out, lse = _forward_dp(q, keys, t, seed, scale, k, clean, noisy, mesh, interpret)
    else:
        out, lse = _forward(q, keys, t, seed, scale, k, clean, noisy, interpret)
    return out, (q, keys, t, out[0], lse)


def _vjp_bwd(k, clean, noisy, mesh, interpret, res, cot):
    q, keys, t, idx, lse = res
    _, g_sub, _, _, g_p, _ = cot
    g_sub, g_p = jnp.asarray(g_sub, jnp.float32), jnp.asarray(g_p, jnp.float32)
    if mesh:
        dq, dk, dt = _backward_dp(q, keys, t, idx, lse, g_sub, g_p, k, mesh, interpret)
    else:
        dq, dk, dt = _backward(q, keys, t, idx, lse, g_sub, g_p, k, interpret)
    return dq, dk, dt.astype(jnp.asarray(t).dtype), None, None


fused_router.defvjp(_vjp_fwd, _vjp_bwd)
fused_router = perfdebug.kernel("fused_router")(fused_router)
