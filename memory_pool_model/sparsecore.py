"""Pool row gathers on the TPU SparseCore (Pallas `tpu_sc`), for memory.MemoryPool's value reads.

A SparseCore is a small gather/scatter processor next to the TensorCores: 16 vector subcores each pull rows from
HBM with indexed DMAs, so a gather of ~1M pool rows per memory layer doesn't spend the TensorCore's scalar core
~15-20 ns per row (pool_overlap_idea: the Pallas row-DMA kernel on the TensorCore was slower than XLA). XLA can
run a SparseCore kernel at the same time as TensorCore work in the same jit.

Hardware: JAX targets the SparseCore on TPU v5p, v6e (Trillium) and newer. v5e has none. v4's embedding units
(BarnaCore) are not exposed to Pallas or jax-tpu-embedding (jax-ml/jax discussion #37613, issue #40093), so v4
falls back to the XLA gather like every other backend.

SparseCore DMAs move 32-bit words only, so a bfloat16 table is read packed: word j of a row holds element j in
its low 16 bits and element j + d/2 in its high 16 bits (two contiguous halves, which unpack with elementwise
ops, no lane shuffles). MemoryPool.read_table builds that packed copy once per step, in place of its bf16 copy.

MEMPOOL_SPARSECORE: "0" (default) XLA gathers; "1" SparseCore gathers (an error where there is none); "auto"
SparseCore where available. MEMPOOL_SC_WINDOW: rows per DMA window per subcore (default: 32 KiB of rows, 8-128).
MEMPOOL_SC_AXES: "core,subcore" (default; the grid is split over every subcore of every SparseCore) or "subcore".
"""

from __future__ import annotations

import functools
import math
import os

import jax
import jax.numpy as jnp

_WINDOW_BYTES = 32 * 1024  # one output block per subcore DMA window (double-buffered by the pipeline)
_LANE_WORDS = 128  # a gathered row must be a whole number of 128-word HBM tiles (v6e, JAX 0.12)


@functools.lru_cache(maxsize=None)
def _info():
    """The chip's SparseCore info (num_cores, num_subcores, num_lanes, dma_granule_size_bytes), or None."""
    if jax.default_backend() != "tpu":
        return None
    try:
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental.pallas import tpu_sc  # noqa: F401  (JAX without SparseCore Pallas: no support)

        return pltpu.get_tpu_info().sparse_core
    except Exception:
        return None


def available() -> bool:
    return _info() is not None


def enabled() -> bool:
    mode = os.environ.get("MEMPOOL_SPARSECORE", "0")
    if mode == "0":
        return False
    if mode == "auto":
        return available()
    if mode == "1":
        if not available():
            raise RuntimeError(f"MEMPOOL_SPARSECORE=1 but this device ({jax.devices()[0].device_kind}, JAX "
                               f"{jax.__version__}) has no SparseCore that Pallas can use (v5p / v6e or newer)")
        return True
    raise ValueError(f"MEMPOOL_SPARSECORE must be 0, 1 or auto, not {mode!r}")


# ---- bfloat16 rows as 32-bit words ----

def pack_bf16(x: jax.Array) -> jax.Array:
    """[..., d] (any float dtype) -> [..., d / 2] uint32 of its bfloat16 rounding: low half = x[..., :d/2], high
    half = x[..., d/2:]."""
    d = x.shape[-1]
    assert d % 2 == 0, "packed bf16 rows need an even width"
    bits = jax.lax.bitcast_convert_type(x.astype(jnp.bfloat16), jnp.uint16).astype(jnp.uint32)
    return bits[..., : d // 2] | (bits[..., d // 2:] << 16)


def unpack_bf16(w: jax.Array) -> jax.Array:
    """pack_bf16's inverse: [..., d / 2] uint32 -> [..., d] bfloat16 (exact)."""
    lo = jax.lax.bitcast_convert_type((w & 0xFFFF).astype(jnp.uint16), jnp.bfloat16)
    hi = jax.lax.bitcast_convert_type((w >> 16).astype(jnp.uint16), jnp.bfloat16)
    return jnp.concatenate([lo, hi], axis=-1)


# ---- the gather ----

def _window(width: int) -> int:
    env = os.environ.get("MEMPOOL_SC_WINDOW")
    if env:
        return int(env)
    # a quarter of the subcore's VMEM per output block (v5p 512 KiB, v6e 256 KiB), double-buffered: the largest
    # window that fits, and the fastest (v6e-8, 1M x 256 f32, 524k reads: window 8/16/32/64 = 3.18/2.16/1.63/1.35
    # ms vs XLA 1.76; win * width = 32k words overflows the 64k-word scratch)
    vmem = getattr(_info(), "vmem_capacity_bytes", None) or 8 * _WINDOW_BYTES
    rows = vmem // 4 // (4 * width)
    return max(8, min(128, rows // 8 * 8))


def _axes():
    return tuple(a.strip() for a in os.environ.get("MEMPOOL_SC_AXES", "core,subcore").split(","))


def _sc_gather(table: jax.Array, idx: jax.Array) -> jax.Array:
    """table [N, w] (32-bit dtype), idx [L] int32 in [0, N) -> table[idx] [L, w], read by the SparseCore."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    assert jnp.dtype(table.dtype).itemsize == 4, "SparseCore DMAs move 32-bit words (pack bf16 rows first)"
    info = _info()
    L, width = idx.shape[0], table.shape[1]
    win = _window(width)
    axes = _axes()
    workers = (info.num_cores if "core" in axes else 1) * info.num_subcores
    padded = math.ceil(L / (win * workers)) * win * workers  # every worker gets whole windows
    ids = jnp.pad(idx.astype(jnp.int32), (0, padded - L)).reshape(1, padded)  # pads read row 0, then dropped
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")

    @pl.kernel(out_type=jax.ShapeDtypeStruct((padded, width), table.dtype), mesh=mesh)
    def kernel(x_hbm, i_hbm, o_hbm):
        def body(i_vmem, o_vmem):
            pltpu.sync_copy(x_hbm.at[i_vmem.at[0]], o_vmem)  # indexed DMA: win rows HBM -> subcore VMEM

        pltpu.emit_pipeline(
            body,
            grid=(padded // win,),
            in_specs=[pl.BlockSpec((1, win), index_map=lambda i: (0, i))],
            out_specs=[pl.BlockSpec((win, width), index_map=lambda i: (i, 0))],
            core_axis_name=axes if len(axes) > 1 else axes[0],
            dimension_semantics=(pltpu.PARALLEL,),
        )(i_hbm, o_hbm)

    return kernel(table, ids)[:L]


@jax.custom_vjp
def _gather_diff(table, idx):
    return _sc_gather(table, idx)


def _gather_fwd(table, idx):
    return _sc_gather(table, idx), (idx, jnp.zeros((0,) + table.shape, table.dtype))


def _gather_bwd(res, g):
    idx, like = res
    shape = like.shape[1:]
    # the table's gradient (only when it isn't read through stop_gradient): XLA's scatter-add, as jnp.take's
    # autodiff would emit
    return jnp.zeros(shape, g.dtype).at[idx].add(g).astype(like.dtype), None


_gather_diff.defvjp(_gather_fwd, _gather_bwd)


def take_rows(table: jax.Array, idx: jax.Array, dp_mesh: str = "", sparsecore: bool | None = None) -> jax.Array:
    """jnp.take(table, idx, axis=0) for a [N, w] table and any idx shape -> [*idx.shape, w].

    On the SparseCore when enabled() (or `sparsecore`); XLA's gather otherwise. A packed table (uint32 from
    pack_bf16) comes back packed: unpack_bf16 the result. dp_mesh: a registered data-parallel mesh (sharded_pool)
    whose data axis splits idx's leading dim; each device then gathers its own rows from its replica of the table
    (a Pallas kernel isn't partitioned automatically)."""
    use = enabled() if sparsecore is None else sparsecore
    if not use:
        return jnp.take(table, idx, axis=0)
    if jnp.dtype(table.dtype).itemsize != 4:
        raise ValueError(f"SparseCore gathers need a 32-bit table, got {table.dtype} (pack_bf16 it)")
    if table.shape[1] % _LANE_WORDS:
        # v6e's indirect DMA slices whole (8, 128) HBM tiles: narrower rows stay on XLA's gather
        return jnp.take(table, idx, axis=0)
    lead = idx.shape

    # packed (integer) tables carry no gradient
    gather = _gather_diff if jnp.issubdtype(table.dtype, jnp.floating) else _sc_gather

    def local(t, i):
        return gather(t, i.reshape(-1)).reshape(*i.shape, t.shape[1])

    if dp_mesh:
        from jax.sharding import PartitionSpec as P

        from . import sharded_pool

        mesh = sharded_pool.get(dp_mesh)[0]
        ax = sharded_pool.AXIS
        if lead[0] % mesh.shape[ax] == 0:
            rest = (None,) * (len(lead) - 1)
            # the table is read-only here (packed / stop_gradient copies); a differentiable replicated table would
            # need its scatter-added gradient summed over the devices
            f = sharded_pool._shard_map(local, mesh, (P(), P(ax, *rest)), P(ax, *rest, None))
            return f(jax.lax.stop_gradient(table), idx)
        return jnp.take(table, idx, axis=0)
    return local(table, idx)
