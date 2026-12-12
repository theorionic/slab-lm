"""Fused TPU kernel for the slab read's attention (slab_pool.SlabTable), softmax(q K_s^T * scale) V_s per slab.

One grid step = one slab: its rows (keys [R, dk], values [R, dv]) and its capacity of queries [C, dk] sit in VMEM,
scores [C, R] never leave the chip. A slab's R rows fit at once, so there is no online softmax; the backward
recomputes the scores instead of storing them. The table may be float32 (cast to bf16 inside the kernel).
v5e, 1,024 slabs x 2,048 rows, keys 32, values 256, fwd+bwd: 14.7 ms at 160 queries per slab (XLA: 23.2), 15.0 ms
at 320 (XLA: 38.1); closer to a float32 reference than the XLA version (6e-3 vs 1.2e-2 relative)."""
import functools
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import perfdebug

_NT = (((1,), (1,)), ((), ()))  # a @ b.T
_TN = (((0,), (0,)), ((), ()))  # a.T @ b


def _fwd_kernel(q_ref, k_ref, v_ref, o_ref, *, scale):
    q = q_ref[0]
    k = k_ref[0].astype(jnp.bfloat16)
    v = v_ref[0].astype(jnp.bfloat16)
    s = jnp.dot(q, k, preferred_element_type=jnp.float32) * scale  # keys are stored [d_key, R]
    p = jnp.exp(s - jnp.max(s, axis=-1, keepdims=True))
    l = jnp.sum(p, axis=-1, keepdims=True)
    o = jnp.dot(p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)
    o_ref[0] = (o / l).astype(o_ref.dtype)


def _bwd_kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref, *, scale):
    q = q_ref[0]
    k = k_ref[0].astype(jnp.bfloat16)
    v = v_ref[0].astype(jnp.bfloat16)
    do = do_ref[0]
    s = jnp.dot(q, k, preferred_element_type=jnp.float32) * scale
    p = jnp.exp(s - jnp.max(s, axis=-1, keepdims=True))
    p = p / jnp.sum(p, axis=-1, keepdims=True)
    pb = p.astype(jnp.bfloat16)
    dv_ref[0] = jax.lax.dot_general(pb, do, _TN, preferred_element_type=jnp.float32).astype(dv_ref.dtype)
    dp = jax.lax.dot_general(do, v, _NT, preferred_element_type=jnp.float32)
    ds = p * (dp - jnp.sum(p * dp, axis=-1, keepdims=True)) * scale
    dsb = ds.astype(jnp.bfloat16)
    dk_ref[0] = jax.lax.dot_general(q, dsb, _TN, preferred_element_type=jnp.float32).astype(dk_ref.dtype)
    dq_ref[0] = jax.lax.dot_general(dsb, k, _NT, preferred_element_type=jnp.float32).astype(dq_ref.dtype)


def _specs(S, C, R, dk, dv):
    blk = lambda a, b: pl.BlockSpec((1, a, b), lambda s: (s, 0, 0))
    return blk(C, dk), blk(dk, R), blk(R, dv), blk(C, dv)


def _params():
    return pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=96 * 1024 * 1024)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def slab_attend(q, keys, values, scale):
    """q [S, C, dk] bf16, keys [S, dk, R] (transposed: R on the lanes), values [S, R, dv] (f32 or bf16) ->
    [S, C, dv] bf16."""
    S, C, dk = q.shape
    R, dv = values.shape[1:]
    qs, ks, vs, os_ = _specs(S, C, R, dk, dv)
    return pl.pallas_call(functools.partial(_fwd_kernel, scale=scale), grid=(S,), in_specs=[qs, ks, vs],
                          out_specs=os_, out_shape=jax.ShapeDtypeStruct((S, C, dv), jnp.bfloat16),
                          compiler_params=_params())(q, keys, values)


def _fwd(q, keys, values, scale):
    return slab_attend(q, keys, values, scale), (q, keys, values)


def _bwd(scale, res, do):
    q, keys, values = res
    S, C, dk = q.shape
    R, dv = values.shape[1:]
    qs, ks, vs, os_ = _specs(S, C, R, dk, dv)
    dq, dk_, dv_ = pl.pallas_call(
        functools.partial(_bwd_kernel, scale=scale), grid=(S,), in_specs=[qs, ks, vs, os_], out_specs=[qs, ks, vs],
        out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype), jax.ShapeDtypeStruct(keys.shape, keys.dtype),
                   jax.ShapeDtypeStruct(values.shape, values.dtype)],
        compiler_params=_params())(q, keys, values, do.astype(jnp.bfloat16))
    return dq, dk_, dv_


slab_attend.defvjp(_fwd, _bwd)
slab_attend = perfdebug.kernel("slab_attend")(slab_attend)


def slab_attend_xla(q, keys, values, scale):
    s = jnp.einsum("scd,sdr->scr", q, keys.astype(jnp.bfloat16)).astype(jnp.float32)
    p = jax.nn.softmax(s * scale, axis=-1)
    return jnp.einsum("scr,srv->scv", p.astype(jnp.bfloat16), values.astype(jnp.bfloat16))


# ---------------------------------------------------------------------------- dropless (ragged) slab read
# The queries are sorted by slab into one list whose per-slab segments start at multiples of 16 rows (ragged_plan),
# and each grid step (slab s, tile j) reads its T queries from that list as a pipelined block at an element offset
# (the next tile's copy overlaps this one's compute): no padded [S, capacity] buffer to fill. A tile past the slab's
# count is skipped, and its block index stays the slab's last active one, so it fetches nothing; the capacity only
# bounds the grid. q comes pre-scaled (no multiply over the [T, R] scores) and rows are normalised by a reciprocal.
# Outputs and dq land in a [S, J * T] slot layout and go back to assignment order with one gather of the real rows.
def _row_block(T, dk):
    def index(s, j, st, ct):
        last = jnp.maximum((ct[s] + T - 1) // T - 1, 0)
        return (pl.multiple_of(st[s] + jnp.minimum(j, last) * T, 16), 0)  # starts16 are 16-aligned

    return pl.BlockSpec((pl.Element(T), pl.Element(dk)), index)  # all dims Element, or none


def _rag_fwd_kernel(starts_ref, counts_ref, q_ref, k_ref, v_ref, o_ref, *, T):
    s, j = pl.program_id(0), pl.program_id(1)

    @pl.when(j * T < counts_ref[s])
    def _():
        sc = jnp.dot(q_ref[...], k_ref[0], preferred_element_type=jnp.float32)
        p = jnp.exp(sc - jnp.max(sc, axis=-1, keepdims=True))
        inv_l = 1.0 / jnp.sum(p, axis=-1, keepdims=True)
        o = jnp.dot(p.astype(jnp.bfloat16), v_ref[0], preferred_element_type=jnp.float32)
        o_ref[...] = (o * inv_l).astype(o_ref.dtype).reshape(o_ref.shape)


def _rag_bwd_kernel(starts_ref, counts_ref, q_ref, do_ref, k_ref, v_ref, dq_ref, dk_ref, dv_ref, dk_acc, dv_acc, *,
                     scale, T, J):
    s, j = pl.program_id(0), pl.program_id(1)
    cnt = counts_ref[s]

    @pl.when(j == 0)
    def _():
        dk_acc[...] = jnp.zeros_like(dk_acc)
        dv_acc[...] = jnp.zeros_like(dv_acc)

    @pl.when(j * T < cnt)
    def _():
        q, do = q_ref[...], do_ref[...]
        k, v = k_ref[0], v_ref[0]
        sc = jnp.dot(q, k, preferred_element_type=jnp.float32)
        p = jnp.exp(sc - jnp.max(sc, axis=-1, keepdims=True))
        valid = (j * T + jax.lax.broadcasted_iota(jnp.int32, (T, 1), 0)) < cnt  # rows past the count: next slab
        p = p * jnp.where(valid, 1.0 / jnp.sum(p, axis=-1, keepdims=True), 0.0)
        dv_acc[...] += jax.lax.dot_general(p.astype(jnp.bfloat16), do, _TN, preferred_element_type=jnp.float32)
        dp = jax.lax.dot_general(do, v, _NT, preferred_element_type=jnp.float32)
        dsb = (p * (dp - jnp.sum(p * dp, axis=-1, keepdims=True))).astype(jnp.bfloat16)
        dk_acc[...] += jax.lax.dot_general(q, dsb, _TN, preferred_element_type=jnp.float32)  # q is pre-scaled
        dq = jax.lax.dot_general(dsb, k, _NT, preferred_element_type=jnp.float32)
        dq_ref[...] = (dq * scale).astype(dq_ref.dtype).reshape(dq_ref.shape)

    @pl.when(j == J - 1)
    def _():
        dk_ref[0] = dk_acc[...].astype(dk_ref.dtype)
        dv_ref[0] = dv_acc[...].astype(dv_ref.dtype)


def _rag_call_fwd(q16, starts16, counts, keys, values, T, J):
    S, dk, R = keys.shape
    dv = values.shape[-1]
    out_spec, out_shape = pl.BlockSpec((1, T, dv), lambda s, j, st, ct: (s, j, 0)), (S, J * T, dv)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2, grid=(S, J),
        in_specs=[_row_block(T, dk),
                  pl.BlockSpec((1, dk, R), lambda s, j, st, ct: (s, 0, 0)),
                  pl.BlockSpec((1, R, dv), lambda s, j, st, ct: (s, 0, 0))],
        out_specs=out_spec)
    return pl.pallas_call(
        functools.partial(_rag_fwd_kernel, T=T), grid_spec=grid,
        out_shape=jax.ShapeDtypeStruct(out_shape, jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary"),
                                             vmem_limit_bytes=96 * 1024 * 1024))(starts16, counts, q16, keys, values)


def _rag_call_bwd(q16, do16, starts16, counts, keys, values, scale, T, J):
    S, dk, R = keys.shape
    dv = values.shape[-1]
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2, grid=(S, J),
        in_specs=[_row_block(T, dk), _row_block(T, dv),
                  pl.BlockSpec((1, dk, R), lambda s, j, st, ct: (s, 0, 0)),
                  pl.BlockSpec((1, R, dv), lambda s, j, st, ct: (s, 0, 0))],
        out_specs=[pl.BlockSpec((1, T, dk), lambda s, j, st, ct: (s, j, 0)),
                   pl.BlockSpec((1, dk, R), lambda s, j, st, ct: (s, 0, 0)),
                   pl.BlockSpec((1, R, dv), lambda s, j, st, ct: (s, 0, 0))],
        scratch_shapes=[pltpu.VMEM((dk, R), jnp.float32), pltpu.VMEM((R, dv), jnp.float32)])
    dq_shape = (S, J * T, dk)
    return pl.pallas_call(
        functools.partial(_rag_bwd_kernel, scale=scale, T=T, J=J), grid_spec=grid,
        out_shape=[jax.ShapeDtypeStruct(dq_shape, jnp.bfloat16), jax.ShapeDtypeStruct(keys.shape, keys.dtype),
                   jax.ShapeDtypeStruct(values.shape, values.dtype)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary"),
                                             vmem_limit_bytes=96 * 1024 * 1024))(starts16, counts, q16, do16, keys,
                                                                                 values)


def ragged_plan(slab_ids: jax.Array, slabs: int, slots: int, T: int):
    """slab_ids [A] -> index plan for slab_attend_ragged: (inv [L] assignment of each row of the 16-aligned sorted
    list (A = empty), starts16 [S], counts [S], dest [A] slot in the [S, slots] layout, keep [A] (False only past
    `slots` picks of one slab), L = A + 16 S + T rows), plus the uncapped picks per slab [S]."""
    a = slab_ids.shape[0]
    ar = jnp.arange(a, dtype=jnp.int32)
    slab_ids = slab_ids.astype(jnp.int32)
    sorted_ids, order = jax.lax.sort((slab_ids, ar), num_keys=1, is_stable=True)
    starts = jnp.searchsorted(sorted_ids, jnp.arange(slabs, dtype=jnp.int32), side="left", method="compare_all")
    counts = jnp.diff(jnp.append(starts, a)).astype(jnp.int32)
    c16 = (counts + 15) // 16 * 16
    starts16 = (jnp.cumsum(c16) - c16).astype(jnp.int32)
    first, first16 = jnp.stack([starts, starts16], axis=1)[sorted_ids].T  # one 2-wide gather, not two
    pos_sorted = ar - first
    rows = a + 16 * slabs + T
    # padding rows read spread-out rows (their results are masked), not one shared row: gathers slow down on a hot row
    inv = (jnp.arange(rows, dtype=jnp.int32) % a).at[first16 + pos_sorted].set(order)
    _, pos = jax.lax.sort((order, pos_sorted), num_keys=1)
    keep = pos < slots
    dest = jnp.where(keep, slab_ids * slots + pos, 0)
    return inv, starts16, jnp.minimum(counts, slots), dest, keep, counts


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10))
def slab_attend_ragged(q, inv, starts16, counts, dest, keep, keys, values, scale, T, J):
    """q [A, dk] bf16 (one row per assignment), the first five ragged_plan arrays, keys [S, dk, R], values
    [S, R, dv] -> [A, dv] bf16 (zero where not keep)."""
    return _rag_fwd(q, inv, starts16, counts, dest, keep, keys, values, scale, T, J)[0]


def _rag_fwd(q, inv, starts16, counts, dest, keep, keys, values, scale, T, J):
    S = keys.shape[0]
    q = q.astype(jnp.float32) * scale  # pre-scaled ([A, dk] instead of [rows, R] multiplies in the kernels)
    q16 = jnp.concatenate([q.astype(jnp.bfloat16), jnp.zeros((1, q.shape[1]), jnp.bfloat16)])[inv]
    o = _rag_call_fwd(q16, starts16, counts, keys, values, T, J).reshape(-1, values.shape[-1])
    out = jnp.where(keep[:, None], o[dest], 0)
    return out, (q16, inv, starts16, counts, dest, keep, keys, values)


def _rag_bwd(scale, T, J, res, do):
    q16, inv, starts16, counts, dest, keep, keys, values = res
    S = keys.shape[0]
    do = jnp.where(keep[:, None], do, 0).astype(jnp.bfloat16)
    do16 = jnp.concatenate([do, jnp.zeros((1, do.shape[1]), jnp.bfloat16)])[inv]
    dq, dk, dv = _rag_call_bwd(q16, do16, starts16, counts, keys, values, scale, T, J)
    dq = jnp.where(keep[:, None], dq.reshape(-1, dq.shape[-1])[dest], 0)
    return dq, None, None, None, None, None, dk, dv


slab_attend_ragged.defvjp(_rag_fwd, _rag_bwd)
slab_attend_ragged = perfdebug.kernel("slab_attend_ragged")(slab_attend_ragged)


# ---------------------------------------------------------------------------- dropless read on a compact tile grid
# The ragged kernel above runs a (slab, tile) grid sized for the capacity (S x J steps, e.g. 512 x 10), where most
# steps are empty tiles that still pay the pipeline's per-step cost. Here the grid is the list of tiles that exist:
# slab s gets max(1, ceil(count_s / T)) tiles (every slab at least one, so every slab's dK / dV block is written),
# numbered in slab order, at most A / T + S in all. Scalar-prefetched per-tile tables give the slab and the first
# row (in the 16-aligned sorted list); steps past the last tile repeat it and do nothing. Outputs and dq land in a
# [tiles * T, d] list (one block per tile), so the gather back to assignment order reads a compact array.
def _exp_dtype():
    """exp of the shifted scores in bfloat16 on chips with a bf16 VPU / EUP (v6e, v7: twice the float32 rate; the
    probabilities enter bf16 matmuls anyway), float32 elsewhere (v4, v5e, v5p). MEMPOOL_SLAB_EXP overrides."""
    env = os.environ.get("MEMPOOL_SLAB_EXP")
    if env:
        return jnp.dtype(env)
    kind = jax.devices()[0].device_kind.lower()
    return jnp.dtype(jnp.bfloat16 if ("v6" in kind or "v7" in kind or "7x" in kind) else jnp.float32)


def tile_plan(counts, starts16, slabs: int, A: int, T: int):
    """counts [S] (capped), starts16 [S] -> (per-tile tables (slab, first row, valid rows, first-of-slab, last-of-
    slab, active) [NT], tiles in use [1], first tile of each slab [S], NT = A // T + S + 1 (static))."""
    nt = jnp.maximum(1, (counts + T - 1) // T).astype(jnp.int32)
    tstart = (jnp.cumsum(nt) - nt).astype(jnp.int32)
    total = tstart[-1] + nt[-1]
    NT = A // T + slabs + 1
    g = jnp.arange(NT, dtype=jnp.int32)
    active = g < total
    gg = jnp.minimum(g, total - 1)  # past the end: the last tile again
    slab = (jnp.searchsorted(tstart, gg, side="right") - 1).astype(jnp.int32)
    j = gg - tstart[slab]
    row = starts16[slab] + j * T
    valid = jnp.clip(counts[slab] - j * T, 0, T).astype(jnp.int32)
    first = (j == 0) & active
    last = (j == nt[slab] - 1) & active
    return (slab, row.astype(jnp.int32), valid, first.astype(jnp.int32), last.astype(jnp.int32),
            active.astype(jnp.int32)), total.reshape(1).astype(jnp.int32), tstart, NT






def _tile_fwd_kernel(sl, rw, vl, fi, la, ac, q_ref, k_ref, v_ref, o_ref, lse_ref):
    g = pl.program_id(0)

    @pl.when(ac[g] == 1)
    def _():
        sc = jnp.dot(q_ref[...], k_ref[0], preferred_element_type=jnp.float32)
        m = jnp.max(sc, axis=-1, keepdims=True)
        e = jnp.exp((sc - m).astype(_exp_dtype())).astype(jnp.bfloat16)  # v6e: bf16 exp at twice the f32 rate
        ones = jnp.ones((e.shape[1], 128), jnp.bfloat16)
        l = jnp.dot(e, ones, preferred_element_type=jnp.float32)[:, :1]  # row sums on the MXU (it has room)
        o = jnp.dot(e, v_ref[0], preferred_element_type=jnp.float32)
        o_ref[...] = (o * (1.0 / l)).astype(o_ref.dtype)
        lse_ref[0] = (m + jnp.log(l)).T  # [1, T] (lane-dense): the backward's softmax without reductions


def _tile_bwd_kernel(sl, rw, vl, fi, la, ac, q_ref, do_ref, o_ref, lse_ref, k_ref, v_ref, dq_ref, dk_ref, dv_ref,
                     dk_acc, dv_acc, *, scale, T):
    g = pl.program_id(0)

    @pl.when(fi[g] == 1)
    def _():
        dk_acc[...] = jnp.zeros_like(dk_acc)
        dv_acc[...] = jnp.zeros_like(dv_acc)

    @pl.when(ac[g] == 1)
    def _():
        q, do = q_ref[...], do_ref[...]
        k, v = k_ref[0], v_ref[0]
        ok = jax.lax.broadcasted_iota(jnp.int32, (T, 1), 0) < vl[g]  # rows past the tile's count: another slab
        sc = jnp.dot(q, k, preferred_element_type=jnp.float32)
        p = jnp.exp((sc - lse_ref[0].T).astype(_exp_dtype())).astype(jnp.bfloat16)
        p = jnp.where(ok, p, 0)
        dv_acc[...] += jax.lax.dot_general(p, do, _TN, preferred_element_type=jnp.float32)
        dp = jax.lax.dot_general(do, v, _NT, preferred_element_type=jnp.float32)
        # sum_r p dp = dO . O (the forward output): a 256-wide row sum instead of a 2,048-wide one
        delta = jnp.sum(do.astype(jnp.float32) * o_ref[...].astype(jnp.float32), axis=-1, keepdims=True)
        dsb = jnp.where(ok, p * (dp - delta).astype(jnp.bfloat16), 0)
        dk_acc[...] += jax.lax.dot_general(q, dsb, _TN, preferred_element_type=jnp.float32)  # q is pre-scaled
        dq = jax.lax.dot_general(dsb, k, _NT, preferred_element_type=jnp.float32)
        dq_ref[...] = (dq * scale).astype(dq_ref.dtype)

    @pl.when(la[g] == 1)
    def _():
        dk_ref[0] = dk_acc[...].astype(dk_ref.dtype)
        dv_ref[0] = dv_acc[...].astype(dv_ref.dtype)


def _tile_call_fwd(q16, tables, total, keys, values, T, NT):
    S, dk, R = keys.shape
    dv = values.shape[-1]
    sl, rw, vl, fi, la, ac = tables
    out_idx = lambda g, sl, rw, vl, fi, la, ac, tot: (jnp.where(ac[g] == 1, g, tot[0] - 1), 0)
    lse_idx = lambda g, sl, rw, vl, fi, la, ac, tot: (jnp.where(ac[g] == 1, g, tot[0] - 1), 0, 0)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=7, grid=(NT,),
        in_specs=[pl.BlockSpec((pl.Element(T), pl.Element(dk)),
                               lambda g, sl, rw, vl, fi, la, ac, tot: (pl.multiple_of(rw[g], 16), 0)),
                  pl.BlockSpec((1, dk, R), lambda g, sl, rw, vl, fi, la, ac, tot: (sl[g], 0, 0)),
                  pl.BlockSpec((1, R, dv), lambda g, sl, rw, vl, fi, la, ac, tot: (sl[g], 0, 0))],
        out_specs=[pl.BlockSpec((T, dv), out_idx),
                   pl.BlockSpec((1, 1, T), lse_idx)])
    kern = lambda sl, rw, vl, fi, la, ac, tot, *refs: _tile_fwd_kernel(sl, rw, vl, fi, la, ac, *refs)
    return pl.pallas_call(
        kern, grid_spec=grid, out_shape=[jax.ShapeDtypeStruct((NT * T, dv), jnp.bfloat16),
                                         jax.ShapeDtypeStruct((NT, 1, T), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=96 * 1024 * 1024))(sl, rw, vl, fi, la, ac, total,
                                                                                 q16, keys, values)


def _tile_call_bwd(q16, do16, o, lse, tables, total, keys, values, scale, T, NT):
    S, dk, R = keys.shape
    dv = values.shape[-1]
    sl, rw, vl, fi, la, ac = tables
    rows = lambda d: pl.BlockSpec((pl.Element(T), pl.Element(d)),
                                  lambda g, sl, rw, vl, fi, la, ac, tot: (pl.multiple_of(rw[g], 16), 0))
    slab = lambda shape: pl.BlockSpec((1,) + shape, lambda g, sl, rw, vl, fi, la, ac, tot: (sl[g], 0, 0))
    out_idx = lambda g, sl, rw, vl, fi, la, ac, tot: (jnp.where(ac[g] == 1, g, tot[0] - 1), 0)
    lse_idx = lambda g, sl, rw, vl, fi, la, ac, tot: (jnp.where(ac[g] == 1, g, tot[0] - 1), 0, 0)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=7, grid=(NT,),
        in_specs=[rows(dk), rows(dv), pl.BlockSpec((T, dv), out_idx), pl.BlockSpec((1, 1, T), lse_idx),
                  slab((dk, R)), slab((R, dv))],
        out_specs=[pl.BlockSpec((T, dk), out_idx), slab((dk, R)), slab((R, dv))],
        scratch_shapes=[pltpu.VMEM((dk, R), jnp.float32), pltpu.VMEM((R, dv), jnp.float32)])
    kern = lambda sl, rw, vl, fi, la, ac, tot, *refs: _tile_bwd_kernel(sl, rw, vl, fi, la, ac, *refs, scale=scale, T=T)
    return pl.pallas_call(
        kern, grid_spec=grid,
        out_shape=[jax.ShapeDtypeStruct((NT * T, dk), jnp.bfloat16), jax.ShapeDtypeStruct(keys.shape, keys.dtype),
                   jax.ShapeDtypeStruct(values.shape, values.dtype)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=96 * 1024 * 1024))(sl, rw, vl, fi, la, ac, total,
                                                                                 q16, do16, o, lse, keys, values)


def ragged_tile_plan(slab_ids: jax.Array, bins: int, S: int, slots: int, T: int):
    """ragged_plan + tile_plan in one pass, without a per-assignment gather of the tile starts: slab_ids [A] (ids
    >= S are empty requests in extra bins) -> (inv [L], tables, total, NT, dest [A] row in the tile list (spread-out
    rows where not kept), keep [A], uncapped picks per bin [bins]). A pick's tile-list row is tstart[slab] * T +
    rank, carried through the plan's sorts."""
    a = slab_ids.shape[0]
    ar = jnp.arange(a, dtype=jnp.int32)
    slab_ids = slab_ids.astype(jnp.int32)
    sorted_ids, order = jax.lax.sort((slab_ids, ar), num_keys=1, is_stable=True)
    starts = jnp.searchsorted(sorted_ids, jnp.arange(bins, dtype=jnp.int32), side="left", method="compare_all")
    counts = jnp.diff(jnp.append(starts, a)).astype(jnp.int32)
    c16 = (counts + 15) // 16 * 16
    starts16 = (jnp.cumsum(c16) - c16).astype(jnp.int32)
    cnt = jnp.minimum(counts, slots)
    tables, total, tstart, NT = tile_plan(cnt[:S], starts16[:S], S, a, T)
    trow = jnp.concatenate([tstart * T, jnp.zeros((bins - S,), jnp.int32)])
    first, first16, row0 = jnp.stack([starts, starts16, trow], axis=1)[sorted_ids].T  # one 3-wide gather
    pos_sorted = ar - first
    rows = a + 16 * bins + T
    # padding rows read spread-out rows (masked in the kernels), not one shared row
    inv = (jnp.arange(rows, dtype=jnp.int32) % a).at[first16 + pos_sorted].set(order, indices_are_sorted=True,
                                                                               unique_indices=True)
    _, pos, drow = jax.lax.sort((order, pos_sorted, row0 + pos_sorted), num_keys=1)
    keep = (pos < slots) & (slab_ids < S)
    dest = jnp.where(keep, drow, ar % (NT * T))
    return inv, tables, total, NT, dest, keep, counts


def tile_dest(slab_ids, pos, keep, tstart, T, NT):
    """Row of each assignment in the [NT * T] tile list (unused assignments: spread-out rows, masked later)."""
    a = slab_ids.shape[0]
    s = jnp.clip(slab_ids, 0, tstart.shape[0] - 1)
    row = (tstart[s] + pos // T) * T + pos % T
    return jnp.where(keep, row, jnp.arange(a, dtype=jnp.int32) % (NT * T))


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10))
def slab_attend_tiles(q, inv, tables, total, dest, keep, keys, values, scale, T, NT):
    """slab_attend_ragged on the compact tile grid: q [A, dk] bf16, inv (ragged_plan), tables / total (tile_plan),
    dest [A] rows in the tile list (tile_dest), keep [A] -> [A, dv] bf16 (zero where not keep)."""
    return _tiles_fwd(q, inv, tables, total, dest, keep, keys, values, scale, T, NT)[0]


def _tiles_fwd(q, inv, tables, total, dest, keep, keys, values, scale, T, NT):
    q = q.astype(jnp.float32) * scale
    q16 = jnp.concatenate([q.astype(jnp.bfloat16), jnp.zeros((1, q.shape[1]), jnp.bfloat16)])[inv]
    o, lse = _tile_call_fwd(q16, tables, total, keys, values, T, NT)
    out = jnp.where(keep[:, None], o[dest], 0)
    return out, (q16, inv, tables, total, dest, keep, keys, values, o, lse)


def _tiles_bwd(scale, T, NT, res, do):
    q16, inv, tables, total, dest, keep, keys, values, o, lse = res
    do = jnp.where(keep[:, None], do, 0).astype(jnp.bfloat16)
    do16 = jnp.concatenate([do, jnp.zeros((1, do.shape[1]), jnp.bfloat16)])[inv]
    dq, dk, dv = _tile_call_bwd(q16, do16, o, lse, tables, total, keys, values, scale, T, NT)
    dq = jnp.where(keep[:, None], dq[dest], 0)
    return dq, None, None, None, None, None, dk, dv


slab_attend_tiles.defvjp(_tiles_fwd, _tiles_bwd)
slab_attend_tiles = perfdebug.kernel("slab_attend_tiles")(slab_attend_tiles)
