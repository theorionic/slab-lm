"""Faster D4 (kv_head_proj) attention on TPU: the entries and the sliding window as two kernels, merged exactly.

The old path (compressed_attention._splash_d4_mha) runs one splash call over the keys [entries | sink | pad | window].
With 512-wide key tiles a 128-token window touches 2-3 key tiles per query tile, and the sink (one key) gets a key
tile of its own, so most of the computed scores are masked out. This module instead computes, per head:

* the entries: splash attention over the T / m entries with the block-causal mask (entry j is visible from query
  j m + m - 1 on). The mask is one shared NumpyMask, so splash deduplicates it over the heads, shrinks its forward grid
  to the non-empty tiles and loads the few partial mask tiles from memory (cheaper on the VPU than computing the
  mask's integer division in the kernel);
* the window: a banded Pallas kernel (below). Query tiles of `bq` rows are processed in sub-chunks of c rows
  (c = the window rounded up to 128); sub-chunk k only scores the 2 c keys of chunks k - 1 and k (one [c, 2c]
  matmul), instead of 2-3 key tiles of 512;
* the merge: softmax over the union [entries | window | sink] from the two partial outputs and their
  log-sum-exps: O = (e^lA OA + e^lB OB) / (e^lA + e^lB + e^0), L = log(e^lA + e^lB + 1). The sink (logit 0, value
  0) is the "+ 1".

Backward (custom_vjp): the flash-attention gradient of a softmax over a union of key sets splits over the sets when
each part uses the FINAL output O and log-sum-exp L: dS = P (dO . v - dO . O) with P = exp(s - L). So the entries'
gradient is splash's fused dkv kernel (_splash_attention_bwd_dkv, called with the merged L and di = rowsum(dO O)) and
the window's is the banded backward kernel below, with the same L and di.

Numerics follow splash: f32 scores, f32 softmax, P @ V in f32 in the forward, P and dS cast to the input dtype in
the backward. The results equal the old kernel's up to float rounding (the sums run in a different order, and the
entries' partial output is rounded to the input dtype before the merge).

The f32 floor: each half alone matches a HIGHEST-precision reference to ~1e-7, but the merge takes exp() of the
kernels' log-sum-exps, whose in-kernel f32 log is good to ~5e-6 absolute; so with f32 inputs (and HIGHEST matmuls)
the split output is within ~2e-5 relative of the exact softmax (the old kernel: ~1e-6). At default precision both
kernels are ~3e-3 from it (their f32 matmuls run as one bf16 pass), and in bf16 the two are equally close to it.

MEMPOOL_D4_FUSE=1 (with the split kernel) moves the glue around the two kernels into them: the forward window kernel
also does the merge (it reads the entries' output and log-sum-exp and writes the merged output and final lse), the
backward window kernel computes di = rowsum(dO O) itself (and hands it to the entries' backward), writes the key /
value gradients in the keys' dtype with the previous tile's spill already folded in (a descending, sequential walk over
the tiles carries the spill in VMEM), and no separate pad / cast / broadcast passes run. Same results up to float
rounding (the same f32 arithmetic in a different place).

MEMPOOL_D4_KERNEL=split selects this path in CompressedAttention (default: the old single splash call). Tiles
(read once per process; defaults measured best on v4 at the main-run shape): MEMPOOL_D4_EBQ / MEMPOOL_D4_EBK
(entries query / key tile, 1024 / 512), MEMPOOL_D4_EBQ_DKV / MEMPOOL_D4_EBK_DKV (their backward tiles, the same by
default), MEMPOOL_D4_EFUSED=0 (splash's separate dq / dkv backward kernels; slower on v4) and MEMPOOL_D4_WBQ (window
query tile, rounded to a multiple of c; 512) / MEMPOOL_D4_WSUB (its sub-chunk rows).
"""

from __future__ import annotations

import functools
import os

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import perfdebug

MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)  # splash's DEFAULT_MASK_VALUE
_NT = (((1,), (1,)), ((), ()))  # a @ b.T
_NN = (((1,), (0,)), ((), ()))  # a @ b


def _round_up(x: int, k: int) -> int:
    return -(-x // k) * k


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v else default


def tiles(T: int, W: int) -> dict:
    """Static tile plan for sequence length T and window W: the padded length Tp, the window chunk c and query tile
    wbq, and the entries query / key tiles ebq / ebk (forward and backward)."""
    we = max(1, min(W, T))  # a window at least T long is plain causal attention
    c = _round_up(we, 128)
    Tp = _round_up(T, c)
    # window query tile: c x the largest divisor of Tp / c that keeps it at most the target
    wbq_t = max(c, _env_int("MEMPOOL_D4_WBQ", 512))
    n = Tp // c
    d = max(k for k in range(1, n + 1) if n % k == 0 and k * c <= wbq_t)
    ebq_t = _env_int("MEMPOOL_D4_EBQ", 1024)
    ebk_t = _env_int("MEMPOOL_D4_EBK", 512)
    ebq = next(t for t in (2048, 1024, 512, 256, 128) if t <= ebq_t and Tp % t == 0)
    return dict(we=we, c=c, Tp=Tp, wbq=c * d, ebq=ebq, ebk=ebk_t)


# ---------------------------------------------------------------------------- the banded window kernel
# One grid step = one query tile of bq rows (a multiple of c). Its keys [tile start - c, tile end) are copied into one
# VMEM slab (the previous c keys, then the tile), so query sub-chunk j (r rows: c when c <= 256, else 256 or 128)
# scores the c + r contiguous slab rows j r .. j r + c + r with one [r, c + r] matmul.
def _sub_rows(c: int, bq: int) -> int:
    """Query rows per sub-chunk: MEMPOOL_D4_WSUB (a multiple of 128 dividing bq; e.g. 256 for v6e's 256-wide MXU),
    else c up to 256 (larger windows: 256 or 128, to stay inside VMEM)."""
    r = _env_int("MEMPOOL_D4_WSUB", 0)
    if r and r % 128 == 0 and bq % r == 0:
        return r
    return c if c <= 256 else (256 if c % 256 == 0 else 128)


def _slab_mask(c: int, r: int, W: int, keys_in_rows: bool):
    """Visibility of slab key kk (relative to the sub-chunk's slab slice; key position = sub-chunk start - c + kk)
    from query offset q (position sub-chunk start + q), the same for every sub-chunk: kk - c <= q and kk - c > q - W.
    Also returns kk, for the keys before the sequence start. Shape [r, c + r] (queries in rows) or [c + r, r]."""
    shape = (c + r, r) if keys_in_rows else (r, c + r)
    kk = lax.broadcasted_iota(jnp.int32, shape, 0 if keys_in_rows else 1)
    q = lax.broadcasted_iota(jnp.int32, shape, 1 if keys_in_rows else 0)
    return (kk <= q + c) & (kk > q + c - W), kk


def _sub_masks(i, c: int, r: int, n_sub: int, W: int, keys_in_rows: bool):
    """Per sub-chunk j: the mask, where the sub-chunks of the first tile also drop the keys before position 0."""
    vis, kk = _slab_mask(c, r, W, keys_in_rows)
    return [vis & ((kk + j * r >= c) | (i > 0)) if j * r < c else vis for j in range(n_sub)]


def _fill_slab(buf, prev_ref, cur_ref, c: int):
    buf[:c, :] = prev_ref[...]
    buf[c:, :] = cur_ref[...]


def _win_fwd_kernel(q_ref, k_ref, v_ref, kp_ref, vp_ref, o_ref, lse_ref, kbuf, vbuf, *, c: int, r: int, n_sub: int,
                    W: int):
    i = pl_program_id(1)
    _fill_slab(kbuf, kp_ref, k_ref, c)
    _fill_slab(vbuf, vp_ref, v_ref, c)
    masks = _sub_masks(i, c, r, n_sub, W, keys_in_rows=False)
    f32 = jnp.float32
    for j in range(n_sub):
        sl, ks = slice(j * r, (j + 1) * r), slice(j * r, j * r + c + r)
        s = lax.dot_general(q_ref[sl, :], kbuf[ks, :], _NT, preferred_element_type=f32)  # [r, c + r]
        s = jnp.where(masks[j], s, MASK_VALUE)
        mx = jnp.max(s, axis=-1, keepdims=True)  # [r, 1]
        p = jnp.exp(s - mx)
        lsum = jnp.sum(p, axis=-1, keepdims=True)
        o = lax.dot_general(p, vbuf[ks, :].astype(f32), _NN, preferred_element_type=f32)  # P V in f32, as splash
        o_ref[sl, :] = (o * (1.0 / lsum)).astype(o_ref.dtype)
        lse = mx + jnp.log(lsum)  # [r, 1] -> lane-major [8, r] (rows identical), as the backward reads it
        lse_ref[:, sl] = jnp.broadcast_to(lse, (r, 128)).T[:8, :]


def _win_bwd_kernel(q_ref, k_ref, v_ref, kp_ref, vp_ref, do_ref, lse_ref, di_ref,
                    dq_ref, dk_ref, dv_ref, dkp_ref, dvp_ref, kbuf, vbuf, dkbuf, dvbuf, *, c: int, r: int, n_sub: int,
                    W: int):
    i = pl_program_id(1)
    _fill_slab(kbuf, kp_ref, k_ref, c)
    _fill_slab(vbuf, vp_ref, v_ref, c)
    dkbuf[...] = jnp.zeros_like(dkbuf)
    dvbuf[...] = jnp.zeros_like(dvbuf)
    masks = _sub_masks(i, c, r, n_sub, W, keys_in_rows=True)  # scores here are [slab keys, queries]
    f32 = jnp.float32
    for j in range(n_sub):
        sl, ks = slice(j * r, (j + 1) * r), slice(j * r, j * r + c + r)
        qj, doj = q_ref[sl, :], do_ref[sl, :]
        kk, vv = kbuf[ks, :], vbuf[ks, :]
        s = lax.dot_general(kk, qj, _NT, preferred_element_type=f32)  # [c + r, r]
        s = jnp.where(masks[j], s, MASK_VALUE)
        p = jnp.exp(s - lse_ref[:1, sl])
        dvbuf[ks, :] += lax.dot_general(p.astype(doj.dtype), doj, _NN, preferred_element_type=f32)
        dp = lax.dot_general(vv, doj, _NT, preferred_element_type=f32)
        ds = (dp - di_ref[:1, sl]) * p
        dkbuf[ks, :] += lax.dot_general(ds.astype(qj.dtype), qj, _NN, preferred_element_type=f32)
        dq_ref[sl, :] = lax.dot_general(ds.T.astype(kk.dtype), kk, _NN, preferred_element_type=f32).astype(dq_ref.dtype)
    dk_ref[...] = dkbuf[c:, :].astype(dk_ref.dtype)
    dv_ref[...] = dvbuf[c:, :].astype(dv_ref.dtype)
    dkp_ref[...] = dkbuf[:c, :].astype(dkp_ref.dtype)  # the previous c keys' share: folded in by window_bwd
    dvp_ref[...] = dvbuf[:c, :].astype(dvp_ref.dtype)


def _col(row, r: int):
    """[1, r] lane-major row -> [r, 1] column (the inverse of the broadcast + transpose the kernels use to write rows)."""
    return jnp.broadcast_to(row, (128, r)).T[:, :1]


def _row(col, r: int):
    """[r, 1] column -> [1, r] lane-major row."""
    return jnp.broadcast_to(col, (r, 128)).T[:1, :]


def _win_fwd_merge_kernel(q_ref, k_ref, v_ref, kp_ref, vp_ref, oa_ref, la_ref, o_ref, lse_ref, kbuf, vbuf, *, c: int,
                          r: int, n_sub: int, W: int):
    """_win_fwd_kernel plus the merge with the entries' partial result (oa, la): softmax over [entries | window | sink]."""
    i = pl_program_id(1)
    _fill_slab(kbuf, kp_ref, k_ref, c)
    _fill_slab(vbuf, vp_ref, v_ref, c)
    masks = _sub_masks(i, c, r, n_sub, W, keys_in_rows=False)
    f32 = jnp.float32
    for j in range(n_sub):
        sl, ks = slice(j * r, (j + 1) * r), slice(j * r, j * r + c + r)
        s = lax.dot_general(q_ref[sl, :], kbuf[ks, :], _NT, preferred_element_type=f32)  # [r, c + r]
        s = jnp.where(masks[j], s, MASK_VALUE)
        mx = jnp.max(s, axis=-1, keepdims=True)  # [r, 1]
        p = jnp.exp(s - mx)
        lsum = jnp.sum(p, axis=-1, keepdims=True)
        ob = lax.dot_general(p, vbuf[ks, :].astype(f32), _NN, preferred_element_type=f32) * (1.0 / lsum)
        lb = mx + jnp.log(lsum)
        la = _col(la_ref[:1, sl], r)
        m2 = jnp.maximum(jnp.maximum(la, lb), 0.0)
        wa, wb = jnp.exp(la - m2), jnp.exp(lb - m2)
        z = wa + wb + jnp.exp(-m2)  # the sink: logit 0, value 0
        o_ref[sl, :] = ((wa * oa_ref[sl, :].astype(f32) + wb * ob) * (1.0 / z)).astype(o_ref.dtype)
        lse_ref[:, sl] = _row(m2 + jnp.log(z), r)


def _win_bwd_fused_kernel(q_ref, k_ref, v_ref, kp_ref, vp_ref, do_ref, o_ref, lse_ref,
                          dq_ref, dk_ref, dv_ref, di_ref, kbuf, vbuf, dkbuf, dvbuf, dkc, dvc, *, c: int, r: int,
                          n_sub: int, W: int, nb: int, bq: int):
    """_win_bwd_kernel with di = rowsum(dO O) computed here (and written out for the entries' backward), and the
    key / value gradient of the c keys before a tile folded into the tile before it: the tiles are walked from the
    last to the first (grid step g = tile nb - 1 - g), the spill of tile i + 1 waits in dkc / dvc."""
    g = pl_program_id(1)
    i = nb - 1 - g
    _fill_slab(kbuf, kp_ref, k_ref, c)
    _fill_slab(vbuf, vp_ref, v_ref, c)
    dkbuf[...] = jnp.zeros_like(dkbuf)
    dvbuf[...] = jnp.zeros_like(dvbuf)

    from jax.experimental import pallas as pl

    @pl.when(g == 0)
    def _():
        dkc[...] = jnp.zeros_like(dkc)
        dvc[...] = jnp.zeros_like(dvc)

    masks = _sub_masks(i, c, r, n_sub, W, keys_in_rows=True)  # scores here are [slab keys, queries]
    f32 = jnp.float32
    for j in range(n_sub):
        sl, ks = slice(j * r, (j + 1) * r), slice(j * r, j * r + c + r)
        qj, doj = q_ref[sl, :], do_ref[sl, :]
        kk, vv = kbuf[ks, :], vbuf[ks, :]
        di = _row(jnp.sum(o_ref[sl, :].astype(f32) * doj.astype(f32), axis=-1, keepdims=True), r)  # [1, r]
        di_ref[:, sl] = di
        s = lax.dot_general(kk, qj, _NT, preferred_element_type=f32)  # [c + r, r]
        s = jnp.where(masks[j], s, MASK_VALUE)
        p = jnp.exp(s - lse_ref[:1, sl])
        dvbuf[ks, :] += lax.dot_general(p.astype(doj.dtype), doj, _NN, preferred_element_type=f32)
        dp = lax.dot_general(vv, doj, _NT, preferred_element_type=f32)
        ds = (dp - di) * p
        dkbuf[ks, :] += lax.dot_general(ds.astype(qj.dtype), qj, _NN, preferred_element_type=f32)
        dq_ref[sl, :] = lax.dot_general(ds.T.astype(kk.dtype), kk, _NN, preferred_element_type=f32).astype(dq_ref.dtype)
    if bq > c:
        dk_ref[:bq - c, :] = dkbuf[c:bq, :].astype(dk_ref.dtype)
        dv_ref[:bq - c, :] = dvbuf[c:bq, :].astype(dv_ref.dtype)
    dk_ref[bq - c:, :] = (dkbuf[bq:, :] + dkc[...]).astype(dk_ref.dtype)  # + the next tile's spill
    dv_ref[bq - c:, :] = (dvbuf[bq:, :] + dvc[...]).astype(dv_ref.dtype)
    dkc[...] = dkbuf[:c, :]  # this tile's spill: the c keys before it, the last rows of tile i - 1
    dvc[...] = dvbuf[:c, :]


def pl_program_id(axis: int):
    from jax.experimental import pallas as pl

    return pl.program_id(axis)


def _win_specs(c: int, bq: int, dh: int):
    from jax.experimental import pallas as pl

    per = bq // c  # tiles of c keys per query tile
    blk = pl.BlockSpec((None, bq, dh), lambda b, i: (b, i, 0))
    prv = pl.BlockSpec((None, c, dh), lambda b, i: (b, jnp.maximum(i * per - 1, 0), 0))
    row = pl.BlockSpec((None, 8, bq), lambda b, i: (b, 0, i))
    spill = pl.BlockSpec((None, c, dh), lambda b, i: (b, i, 0))
    return blk, prv, row, spill


def _call(kern, grid, in_specs, out_specs, out_shape, scratch, interpret, name):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    return pl.pallas_call(
        kern, out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=0, grid=grid, in_specs=in_specs,
                                               out_specs=out_specs, scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        interpret=interpret, name=name)


def window_fwd(q, k, v, *, c: int, bq: int, W: int, interpret: bool = False):
    """q / k / v [BH, Tp, dh] -> (o [BH, Tp, dh] float32, lse [BH, 8, Tp] float32 (8 equal rows)): softmax
    attention of every query over the keys t - W < s <= t (W <= c)."""
    from jax.experimental.pallas import tpu as pltpu

    BH, Tp, dh = q.shape
    blk, prv, row, _ = _win_specs(c, bq, dh)
    r = _sub_rows(c, bq)
    kern = functools.partial(_win_fwd_kernel, c=c, r=r, n_sub=bq // r, W=W)
    scratch = [pltpu.VMEM((bq + c, dh), k.dtype), pltpu.VMEM((bq + c, dh), v.dtype)]
    out_shape = [jax.ShapeDtypeStruct((BH, Tp, dh), jnp.float32), jax.ShapeDtypeStruct((BH, 8, Tp), jnp.float32)]
    return _call(kern, (BH, Tp // bq), [blk, blk, blk, prv, prv], [blk, row], out_shape, scratch, interpret,
                 "d4_window_fwd")(q, k, v, k, v)


def window_bwd(q, k, v, do, lse, di, *, c: int, bq: int, W: int, interpret: bool = False):
    """The window's share of the attention gradient given the FINAL lse / di ([BH, 8, Tp], rows equal) -> dq, dk,
    dv [BH, Tp, dh] float32."""
    from jax.experimental.pallas import tpu as pltpu

    BH, Tp, dh = q.shape
    nb = Tp // bq
    blk, prv, row, spill = _win_specs(c, bq, dh)
    r = _sub_rows(c, bq)
    kern = functools.partial(_win_bwd_kernel, c=c, r=r, n_sub=bq // r, W=W)
    f32 = jnp.float32
    scratch = [pltpu.VMEM((bq + c, dh), k.dtype), pltpu.VMEM((bq + c, dh), v.dtype),
               pltpu.VMEM((bq + c, dh), f32), pltpu.VMEM((bq + c, dh), f32)]
    # MEMPOOL_D4_WOUT=bf16: the key / value gradients leave the kernel in the keys' dtype (they are cast to it right
    # after anyway), half the HBM bytes written here and read back by the fold and the cast; dq stays float32 (it is
    # added to the entries' share first). The fold then adds the c shared rows after one rounding each.
    kvt = k.dtype if os.environ.get("MEMPOOL_D4_WOUT", "f32") == "bf16" else f32
    out_shape = ([jax.ShapeDtypeStruct((BH, Tp, dh), f32)] + [jax.ShapeDtypeStruct((BH, Tp, dh), kvt)] * 2
                 + [jax.ShapeDtypeStruct((BH, nb * c, dh), kvt)] * 2)
    dq, dk, dv, dkp, dvp = _call(kern, (BH, nb), [blk, blk, blk, prv, prv, blk, row, row],
                                 [blk, blk, blk, spill, spill], out_shape, scratch, interpret,
                                 "d4_window_bwd")(q, k, v, k, v, do, lse, di)

    def fold(d, sp):  # tile i's spill is the gradient of the c keys before it: the last c rows of tile i - 1
        sp = jnp.pad(sp.reshape(BH, nb, c, dh)[:, 1:], ((0, 0), (0, 1), (bq - c, 0), (0, 0)))
        return d + sp.reshape(BH, Tp, dh)

    return dq, fold(dk, dkp), fold(dv, dvp)


def window_fwd_merge(q, k, v, oa, la, *, c: int, bq: int, W: int, interpret: bool = False):
    """window_fwd with the merge: q / k / v / oa [BH, Tp, dh] (oa: the entries' normalised output), la [BH, 1, Tp] (its
    log-sum-exp) -> (merged output [BH, Tp, dh] in oa's dtype, final lse [BH, 1, Tp] float32)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    BH, Tp, dh = q.shape
    blk, prv, _, _ = _win_specs(c, bq, dh)
    row = pl.BlockSpec((None, 1, bq), lambda b, i: (b, 0, i))
    r = _sub_rows(c, bq)
    kern = functools.partial(_win_fwd_merge_kernel, c=c, r=r, n_sub=bq // r, W=W)
    scratch = [pltpu.VMEM((bq + c, dh), k.dtype), pltpu.VMEM((bq + c, dh), v.dtype)]
    out_shape = [jax.ShapeDtypeStruct((BH, Tp, dh), oa.dtype), jax.ShapeDtypeStruct((BH, 1, Tp), jnp.float32)]
    return _call(kern, (BH, Tp // bq), [blk, blk, blk, prv, prv, blk, row], [blk, row], out_shape, scratch, interpret,
                 "d4_window_fwd_merge")(q, k, v, k, v, oa, la)


def window_bwd_fused(q, k, v, do, o, lse, *, c: int, bq: int, W: int, interpret: bool = False):
    """The window's share of the attention gradient from the FINAL output o and lse [BH, 1, Tp]: -> dq [BH, Tp, dh]
    float32, dk, dv [BH, Tp, dh] in k's dtype, di = rowsum(do o) [BH, 1, Tp] float32."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    BH, Tp, dh = q.shape
    nb = Tp // bq
    per = bq // c
    rev = lambda g: nb - 1 - g
    blk = pl.BlockSpec((None, bq, dh), lambda b, g: (b, rev(g), 0))
    prv = pl.BlockSpec((None, c, dh), lambda b, g: (b, jnp.maximum(rev(g) * per - 1, 0), 0))
    row = pl.BlockSpec((None, 1, bq), lambda b, g: (b, 0, rev(g)))
    r = _sub_rows(c, bq)
    kern = functools.partial(_win_bwd_fused_kernel, c=c, r=r, n_sub=bq // r, W=W, nb=nb, bq=bq)
    f32 = jnp.float32
    scratch = [pltpu.VMEM((bq + c, dh), k.dtype), pltpu.VMEM((bq + c, dh), v.dtype),
               pltpu.VMEM((bq + c, dh), f32), pltpu.VMEM((bq + c, dh), f32),
               pltpu.VMEM((c, dh), f32), pltpu.VMEM((c, dh), f32)]
    out_shape = [jax.ShapeDtypeStruct((BH, Tp, dh), f32), jax.ShapeDtypeStruct((BH, Tp, dh), k.dtype),
                 jax.ShapeDtypeStruct((BH, Tp, dh), v.dtype), jax.ShapeDtypeStruct((BH, 1, Tp), f32)]
    call = pl.pallas_call(
        kern, out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=0, grid=(BH, nb),
                                               in_specs=[blk, blk, blk, prv, prv, blk, blk, row],
                                               out_specs=[blk, blk, blk, row], scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=interpret, name="d4_window_bwd_fused")
    return call(q, k, v, k, v, do, o, lse)


# ---------------------------------------------------------------------------- the entries (splash) kernel
@functools.lru_cache(maxsize=None)
def _entries_kernel(H: int, Tp: int, Ne: int, m: int, bq: int, bk: int, interpret: bool):
    """splash MHA over Ne (padded) entries with the block-causal mask, returning the log-sum-exp too."""
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm

    # entry j is complete (visible) from query position j m + m - 1 on; padded entries (j >= N) are never visible to
    # a real query (t < T means (t + 1) // m <= N)
    arr = (m * np.arange(Ne)[None, :] + (m - 1)) <= np.arange(Tp)[:, None]
    mask = sm.MultiHeadMask([sm.NumpyMask(arr)] * H)  # one shared object: deduplicated over the heads
    bqb = _env_int("MEMPOOL_D4_EBQ_DKV", bq)
    bkb = _env_int("MEMPOOL_D4_EBK_DKV", bk)
    # MEMPOOL_D4_EFUSED=0: separate dq and dkv backward kernels (both on grids shrunk to the non-empty tiles)
    # instead of splash's fused one (which visits every tile and writes a dq partial per key tile)
    fused = _env_int("MEMPOOL_D4_EFUSED", 1) == 1
    dq_tiles = {} if fused else dict(block_q_dq=bqb, block_kv_dq=bkb)
    t = sk.BlockSizes(block_q=bq, block_kv=bk, block_kv_compute=bk, block_q_dkv=bqb, block_kv_dkv=bkb,
                      block_kv_dkv_compute=bkb, use_fused_bwd_kernel=fused, **dq_tiles)
    with jax.ensure_compile_time_eval():
        return sk.make_splash_mha_single_device(mask, block_sizes=t, save_residuals=True, interpret=interpret)


def _entries_bwd(kern, q, k, v, lse, do, di):
    """The entries' share of the gradient: splash's fused dkv kernel with the merged lse / di ([H, Tp])."""
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk

    bs = kern.kwargs["block_sizes"]

    def collapsed(info):  # as splash's own entry point does
        if info is None or info.partial_mask_blocks is None:
            return info
        return info._replace(partial_mask_blocks=info.partial_mask_blocks.reshape(
            -1, *info.partial_mask_blocks.shape[-2:]))

    common = dict(is_mqa=False, mask_value=kern.kwargs["mask_value"], attn_logits_soft_cap=None,
                  q_layout=bs.q_layout, k_layout=bs.k_layout, v_layout=bs.v_layout,
                  mask_function=kern.kwargs["mask_function"], interpret=kern.kwargs["interpret"])
    dq, dk, dv = sk._splash_attention_bwd_dkv(
        q, k, v, None, None, lse, do, di, bq=bs.block_q_dkv, bkv=bs.block_kv_dkv,
        bkv_compute=bs.block_kv_dkv_compute, mask_info=collapsed(kern.dkv_mask_info),
        use_fused_bwd_kernel=bs.use_fused_bwd_kernel, **common)
    if not bs.use_fused_bwd_kernel:
        dq = sk._splash_attention_bwd_dq(q, k, v, None, None, lse, do, di, bq=bs.block_q_dq, bkv=bs.block_kv_dq,
                                         mask_info=collapsed(kern.dq_mask_info), **common)
    return dq, dk, dv


# ---------------------------------------------------------------------------- the split D4 attention
@functools.lru_cache(maxsize=None)
def _split_fn(H: int, T: int, N: int, dh: int, m: int, W: int, interpret: bool, fuse: bool = False):
    """The custom_vjp function q [B, H, T, dh], ke / ve [B, H, N, dh], kw / vw [B, H, T, dh] -> out [B, H, T, dh]
    (q's dtype), for one static shape."""
    p = tiles(T, W)
    c, Tp, wbq, ebq = p["c"], p["Tp"], p["wbq"], p["ebq"]
    ebk = p["ebk"]
    Ne = _round_up(max(N, 1), 128)
    ebk = max(t for t in (2048, 1024, 512, 256, 128) if t <= max(ebk, 128) and Ne % t == 0)
    ekern = _entries_kernel(H, Tp, Ne, m, ebq, ebk, interpret)
    we = p["we"]

    def pad_t(x, n):  # pad axis 2 of [B, H, L, dh] to n rows
        return x if x.shape[2] == n else jnp.pad(x, ((0, 0), (0, 0), (0, n - x.shape[2]), (0, 0)))

    def fwd_parts(q, ke, ve, kw, vw):
        B = q.shape[0]
        qp, kwp, vwp = pad_t(q, Tp), pad_t(kw, Tp), pad_t(vw, Tp)
        kep, vep = pad_t(ke, Ne), pad_t(ve, Ne)
        oa, (la,) = jax.vmap(ekern)(qp, kep, vep)  # [B, H, Tp, dh] (q dtype), [B, H, Tp]
        flat = lambda x: x.reshape(B * H, Tp, dh)
        if fuse:  # the merge happens in the window kernel
            o, lse = window_fwd_merge(flat(qp), flat(kwp), flat(vwp), flat(oa.astype(q.dtype)), la.reshape(B * H, 1, Tp),
                                      c=c, bq=wbq, W=we, interpret=interpret)
            return o.reshape(B, H, Tp, dh), lse.reshape(B, H, Tp)
        ob, lb = window_fwd(flat(qp), flat(kwp), flat(vwp), c=c, bq=wbq, W=we, interpret=interpret)
        ob, lb = ob.reshape(B, H, Tp, dh), lb[:, 0].reshape(B, H, Tp)
        # softmax over [entries | window | sink (logit 0, value 0)]
        mx = jnp.maximum(jnp.maximum(la, lb), 0.0)
        wa, wb = jnp.exp(la - mx), jnp.exp(lb - mx)
        z = wa + wb + jnp.exp(-mx)
        o = (wa[..., None] * oa.astype(jnp.float32) + wb[..., None] * ob) * (1.0 / z)[..., None]
        return o.astype(q.dtype), mx + jnp.log(z)  # [B, H, Tp, dh], [B, H, Tp]

    @jax.custom_vjp
    def attend(q, ke, ve, kw, vw):
        return fwd_parts(q, ke, ve, kw, vw)[0][:, :, :T]

    def attend_fwd(q, ke, ve, kw, vw):
        o, lse = fwd_parts(q, ke, ve, kw, vw)
        return o[:, :, :T], (q, ke, ve, kw, vw, o, lse)

    def attend_bwd(res, do):
        q, ke, ve, kw, vw, o, lse = res
        B = q.shape[0]
        qp, kwp, vwp = pad_t(q, Tp), pad_t(kw, Tp), pad_t(vw, Tp)
        kep, vep = pad_t(ke, Ne), pad_t(ve, Ne)
        dop = pad_t(do.astype(q.dtype), Tp)
        if fuse:
            flat = lambda x: x.reshape(B * H, Tp, dh)
            dqb, dkw, dvw, di = window_bwd_fused(flat(qp), flat(kwp), flat(vwp), flat(dop), flat(o),
                                                 lse.reshape(B * H, 1, Tp), c=c, bq=wbq, W=we, interpret=interpret)
            dqa, dke, dve = jax.vmap(lambda *a: _entries_bwd(ekern, *a))(qp, kep, vep, lse, dop, di.reshape(B, H, Tp))
            dq = dqa.astype(jnp.float32) + dqb.reshape(B, H, Tp, dh)
            back = lambda x, n, like: x.reshape(B, H, -1, dh)[:, :, :n].astype(like.dtype)
            return (back(dq, T, q), dke[:, :, :N].astype(ke.dtype), dve[:, :, :N].astype(ve.dtype),
                    back(dkw, T, kw), back(dvw, T, vw))
        di = jnp.einsum("bhtd,bhtd->bht", o.astype(jnp.float32), dop.astype(jnp.float32))
        dqa, dke, dve = jax.vmap(lambda *a: _entries_bwd(ekern, *a))(qp, kep, vep, lse, dop, di)
        flat = lambda x: x.reshape(B * H, Tp, dh)
        rows = lambda x: jnp.broadcast_to(x.reshape(B * H, 1, Tp), (B * H, 8, Tp))
        dqb, dkw, dvw = window_bwd(flat(qp), flat(kwp), flat(vwp), flat(dop), rows(lse), rows(di), c=c, bq=wbq, W=we,
                                   interpret=interpret)
        dq = dqa.astype(jnp.float32) + dqb.reshape(B, H, Tp, dh)
        back = lambda x, n, like: x.reshape(B, H, -1, dh)[:, :, :n].astype(like.dtype)
        return (back(dq, T, q), dke[:, :, :N].astype(ke.dtype), dve[:, :, :N].astype(ve.dtype),
                back(dkw, T, kw), back(dvw, T, vw))

    attend.defvjp(attend_fwd, attend_bwd)
    return attend


def supported(T: int, W: int) -> bool:
    """Whether the split kernel handles this window (window chunks above 1,024 keys overflow v4's VMEM: such calls
    keep the old kernel), and whether this JAX's splash still has the private backward functions with the arguments
    used here (checked once; a JAX upgrade that changes them falls back to the old kernel instead of failing)."""
    return tiles(T, W)["c"] <= 1024 and _splash_api_ok()


@functools.lru_cache(maxsize=None)
def _splash_api_ok() -> bool:
    import inspect

    try:
        from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk

        need = {"_splash_attention_bwd_dkv": {"bq", "bkv", "bkv_compute", "is_mqa", "mask_info", "mask_value",
                                              "attn_logits_soft_cap", "use_fused_bwd_kernel", "q_layout", "k_layout",
                                              "v_layout", "mask_function", "interpret"},
                "_splash_attention_bwd_dq": {"bq", "bkv", "is_mqa", "mask_info", "mask_value", "mask_function"},
                "_make_splash_attention": {"save_residuals", "block_sizes"}}
        for name, args in need.items():
            if not args <= set(inspect.signature(getattr(sk, name)).parameters):
                raise TypeError(name)
        return True
    except (ImportError, AttributeError, TypeError, ValueError) as e:
        import warnings

        warnings.warn(f"d4_kernels: splash API differs ({e!r}); using the old D4 kernel")
        return False


@perfdebug.kernel("split_d4_mha")
def split_d4_mha(q, ke, ve, kw, vw, m: int, W: int):
    """Drop-in for compressed_attention._splash_d4_mha's per-device body: q [B, H, T, dh] (scaled), entries ke / ve
    [B, H, N, dh], window kw / vw [B, H, T, dh] -> [B, H, T, dh] in q's dtype."""
    B, H, T, dh = q.shape
    fn = _split_fn(H, T, ke.shape[2], dh, m, W, jax.default_backend() != "tpu",
                   os.environ.get("MEMPOOL_D4_FUSE", "0") == "1")
    return fn(q, ke, ve.astype(ke.dtype), kw.astype(ke.dtype), vw.astype(ke.dtype))
