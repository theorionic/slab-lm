"""Pool value table sharded by rows across the data-parallel devices.

With a replicated pool every device holds the whole table and, every step,
the devices exchange the gradients of every row read (or all-reduce the whole
table): data parallel scaled 1.24-1.35x on 2 GPUs. Here device d owns rows
[d * N/P, (d + 1) * N/P) of the values and of their Adam moments, and only
the rows actually read move between devices:

  forward   each device buckets its reads by owner, an all-to-all sends the
            row ids to the owners, the owners gather their rows and a second
            all-to-all sends the vectors back;
  backward  each read's gradient contribution goes the same way to its owner,
            which scatter-adds into its own rows (lazy Adam then runs on the
            local rows only).

Buckets have a fixed size, `capacity` x the average number of reads per
(device, owner) pair. Reads beyond it are dropped (read as zero, no gradient)
and counted, as in mixture-of-experts token dropping; with enough capacity
nothing is dropped and training matches a single device (tested).

read="owner" (read(), row_grads_owner()) moves the computation to the rows
instead of the rows to the computation: only (row id, token, weight) go to
the owners, which sum their weighted rows per token and send back one
[tokens, D] partial read per device pair. In the backward the read gradients
are all-gathered; each owner computes the routing-weight gradients (one
scalar per read goes back) and, in row_grads_owner, its own rows' gradient.
Per step and memory layer at 16,384 tokens x 32 reads per v5e chip, the rows
path moves 2 x 1.07 GB of padded float32 rows per chip, this one about
3 x 134 MB (half in bfloat16).
"""

from __future__ import annotations

import functools
import inspect
import math
import uuid
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

AXIS = "data"
_REGISTRY: Dict[str, Tuple[object, float]] = {}
_READ: Dict[str, Tuple[str, str]] = {}


def register(mesh, capacity: float, read: str = "rows", comm: str = "float32") -> str:
    """Make a mesh available to the model by name (module attributes must be
    hashable); returns the name to put in ModelConfig.pool_mesh. read: "rows"
    (fetch / row_grads) or "owner" (read); comm: dtype of the partial reads
    and read gradients the owner path sends."""
    if read not in ("rows", "owner"):
        raise ValueError(f"unknown sharded read {read!r}")
    name = f"mesh-{uuid.uuid4().hex[:8]}"
    _REGISTRY[name] = (mesh, capacity)
    _READ[name] = (read, comm)
    return name


def get(name: str):
    return _REGISTRY[name]


def read_mode(name: str) -> str:
    return _READ.get(name, ("rows", "float32"))[0]


# MANUAL > 0: tracing inside the Trainer's manual data-axis region (MEMPOOL_GRAD_REDUCE=defer / scatter,
# Trainer._manual_accumulate): the whole microbatch already runs per device (shard_map over "data"), so a model-level
# shard_map is the function itself on the local arrays (specs describe how the arrays are split, and they already are),
# and its collectives over "data" (all_to_all, psum) work as they are. The value is the number of devices.
MANUAL = 0


def _shard_map(f, mesh, in_specs, out_specs):
    if MANUAL:
        return f
    try:
        from jax import shard_map
    except ImportError:  # older JAX
        from jax.experimental.shard_map import shard_map
    flag = "check_vma" if "check_vma" in inspect.signature(shard_map).parameters else "check_rep"
    return shard_map(f, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **{flag: False})


def bucket_capacity(n_requests: int, n_dev: int, capacity: float) -> int:
    return max(8, int(math.ceil(capacity * n_requests / n_dev / 8.0)) * 8)


def _route(slots: jax.Array, rows_per: int, n_dev: int, cap: int):
    """Bucket local read requests by owner.

    slots [R] global row ids. Returns keep [R] (fits in its bucket), flat [R]
    (index into the flattened [n_dev * cap] buckets; n_dev * cap when
    dropped) and send [n_dev, cap] (local row id at the owner, -1 empty)."""
    owner = slots // rows_per
    local = slots % rows_per
    onehot = (owner[:, None] == jnp.arange(n_dev)).astype(jnp.int32)  # [R, P]
    pos = jnp.sum((jnp.cumsum(onehot, axis=0) - 1) * onehot, axis=1)  # rank within its owner's bucket
    keep = pos < cap
    flat = jnp.where(keep, owner * cap + pos, n_dev * cap)
    send = jnp.full((n_dev * cap,), -1, jnp.int32).at[flat].set(local.astype(jnp.int32), mode="drop")
    return keep, flat, send.reshape(n_dev, cap)


def _fetch_local(slots, values, *, n_dev, capacity):
    """Per device: slots [m, H, k] (global ids), values [N/P, D] (own rows)."""
    shape = slots.shape
    r = slots.reshape(-1)
    rows_per, d = values.shape
    cap = bucket_capacity(r.shape[0], n_dev, capacity)
    keep, flat, send = _route(r, rows_per, n_dev, cap)
    recv = jax.lax.all_to_all(send, AXIS, 0, 0, tiled=True)  # [n_dev, cap]: requests from each device
    rows = jnp.take(values, jnp.clip(recv, 0), axis=0)
    rows = jnp.where((recv >= 0)[..., None], rows, jnp.zeros((), values.dtype))  # [n_dev, cap, D]
    back = jax.lax.all_to_all(rows, AXIS, 0, 0, tiled=True)  # [n_dev, cap, D]: answers from each owner
    out = jnp.take(back.reshape(n_dev * cap, d), jnp.minimum(flat, n_dev * cap - 1), axis=0)
    out = jnp.where(keep[:, None], out, jnp.zeros((), values.dtype))
    dropped = jax.lax.psum(jnp.sum(~keep).astype(jnp.float32), AXIS)
    return out.reshape(*shape, d), dropped


def fetch(mesh_name: str, values: jax.Array, slots: jax.Array):
    """Rows `slots` [M, H, k] of the row-sharded table `values` [N, D], with
    M sharded over the data axis. Returns ([M, H, k, D], reads dropped)."""
    mesh, capacity = get(mesh_name)
    n_dev = mesh.shape[AXIS]
    f = functools.partial(_fetch_local, n_dev=n_dev, capacity=capacity)
    return _shard_map(f, mesh, in_specs=(P(AXIS), P(AXIS, None)), out_specs=(P(AXIS), P()))(slots, values)


def fetch_contribs(slots, weights, grad):
    """One gradient row per fetch: slots / weights [..., H, k] and grad, the gradient reaching the read:
    [..., D] when the read sums the heads, [..., H, D] when it keeps them apart (head_concat), or
    [..., H, k, D] when it is already one gradient per fetched row (PEER rows).
    Returns (slots [R], contribs [R, D]) with R = all fetches."""
    H, k = slots.shape[-2:]
    d = grad.shape[-1]
    if grad.ndim == slots.ndim + 1:
        return slots.reshape(-1), grad.reshape(-1, d)
    w = jax.lax.stop_gradient(weights).reshape(-1, H, k, 1)
    g = grad.reshape(-1, H, 1, d) if grad.ndim == slots.ndim else grad.reshape(-1, 1, 1, d)
    return slots.reshape(-1), (w * g).reshape(-1, d)


def _row_grads_local(slots_list, weights_list, grads_list, *, rows_per, n_dev, capacity):
    """Per device: gradient of the loss w.r.t. its own rows, [N/P, D]."""
    d = grads_list[0].shape[-1]
    g_local = jnp.zeros((rows_per, d), jnp.float32)
    for sl, w, g in zip(slots_list, weights_list, grads_list):
        r, contrib = fetch_contribs(sl, w, g)  # one row per read
        cap = bucket_capacity(r.shape[0], n_dev, capacity)
        _, flat, send = _route(r, rows_per, n_dev, cap)
        buf = jnp.zeros((n_dev * cap, d), jnp.float32).at[flat].set(contrib, mode="drop")
        recv = jax.lax.all_to_all(buf.reshape(n_dev, cap, d), AXIS, 0, 0, tiled=True)
        recv_ids = jax.lax.all_to_all(send, AXIS, 0, 0, tiled=True)
        ids = jnp.where(recv_ids >= 0, recv_ids, rows_per).reshape(-1)
        g_local = g_local.at[ids].add(recv.reshape(-1, d), mode="drop")
    return g_local


def row_grads(mesh_name: str, pool_size: int, slots: List[jax.Array], weights: List[jax.Array],
              grads: List[jax.Array]) -> jax.Array:
    """Row-sharded [N, D] gradient of the pool values from each memory
    layer's reads (slots/weights [B, T, H, k]) and the gradient reaching each
    read (grads [B, T, D]); batch sharded over the data axis."""
    mesh, capacity = get(mesh_name)
    n_dev = mesh.shape[AXIS]
    f = functools.partial(_row_grads_local, rows_per=pool_size // n_dev, n_dev=n_dev, capacity=capacity)
    spec = [P(AXIS)] * len(slots)
    return _shard_map(f, mesh, in_specs=(spec, spec, spec), out_specs=P(AXIS, None))(
        list(slots), list(weights), list(grads))


# ------------------------------------------------- reads computed at the owner
def _owner_requests(slots, weights, rows_per, n_dev, cap):
    """slots / weights [m, R] (R reads per token). Bucket the reads by owner
    (as _route) and return, besides keep / flat, the per-owner requests
    [n_dev, cap]: local row id (-1 empty), token, weight. Tokens ascend within
    a bucket (reads are taken in token order); empty places get the last
    token, so they stay sorted."""
    m, R = slots.shape
    keep, flat, ids = _route(slots.reshape(-1), rows_per, n_dev, cap)
    tok = jnp.repeat(jnp.arange(m, dtype=jnp.int32), R)
    tok = jnp.full((n_dev * cap,), m - 1, jnp.int32).at[flat].set(tok, mode="drop").reshape(n_dev, cap)
    w = jnp.zeros((n_dev * cap,), jnp.float32).at[flat].set(weights.reshape(-1).astype(jnp.float32),
                                                             mode="drop").reshape(n_dev, cap)
    return keep, flat, ids, tok, w


def _read_fwd_local(slots, weights, values, *, n_dev, capacity, comm):
    """Per device: slots / weights [m, H, k], values [N/P, D] (own rows) ->
    (read [m, D] float32, dropped, residuals for the backward)."""
    m = slots.shape[0]
    rows_per, d = values.shape
    R = slots.size // m
    cap = bucket_capacity(m * R, n_dev, capacity)
    keep, flat, ids, tok, w = _owner_requests(slots.reshape(m, R), weights.reshape(m, R), rows_per, n_dev, cap)
    ids, tok, w = (jax.lax.all_to_all(x, AXIS, 0, 0, tiled=True) for x in (ids, tok, w))  # requests from each device
    valid = ids >= 0
    # Gathered once, in the message dtype, for both uses below (the partial
    # reads and the backward's residual). Without the barrier XLA fuses the
    # gather into each consumer and runs it twice; a float32 barrier made it
    # recompute the partial-read scatter instead. v5e, 655k rows per layer:
    # 355 -> 338 ms per step on one chip.
    rows = jax.lax.optimization_barrier(jnp.take(values, jnp.clip(ids, 0), axis=0).astype(comm))
    contrib = jnp.where(valid, w, 0.0)[..., None] * rows.astype(jnp.float32)
    # sum per (requesting device, token); indices ascend, so the scatter is a segment sum
    seg = (jnp.arange(n_dev, dtype=jnp.int32)[:, None] * m + tok).reshape(-1)
    part = jnp.zeros((n_dev * m, d), jnp.float32).at[seg].add(contrib.reshape(-1, d), indices_are_sorted=True)
    part = jax.lax.all_to_all(part.reshape(n_dev, m, d).astype(comm), AXIS, 0, 0, tiled=True)  # [owner, m, D]
    out = jnp.sum(part.astype(jnp.float32), axis=0)
    dropped = jax.lax.psum(jnp.sum(~keep).astype(jnp.float32), AXIS)
    # the gathered rows are kept for the backward instead of gathered again there
    return out, dropped, (keep, flat, ids, tok, rows)


def _gather_read_grads(g, tok, comm):
    """Every device's read gradients g [m, D] (all-gathered) at the requests
    tok [n_dev, cap] this owner received -> [n_dev, cap, D] float32."""
    G = jax.lax.all_gather(g.astype(comm), AXIS, axis=0, tiled=False)  # [n_dev, m, D]
    return jnp.take_along_axis(G, tok[..., None], axis=1).astype(jnp.float32)


def _read_bwd_local(keep, flat, ids, tok, rows, g, *, n_dev, comm, k_shape):
    """Per device: g [m, D] (gradient of the read) -> d weights [m, H, k]: each
    owner dots the read gradients with its rows, one scalar per read goes back."""
    m = g.shape[0]
    gt = _gather_read_grads(g, tok, comm)
    dw = jnp.where(ids >= 0, jnp.sum(gt * rows.astype(jnp.float32), axis=-1), 0.0)  # [n_dev, cap]
    back = jax.lax.all_to_all(dw, AXIS, 0, 0, tiled=True).reshape(-1)  # [n_dev * cap] to the requesting device
    dw = jnp.where(keep, jnp.take(back, jnp.minimum(flat, back.shape[0] - 1)), 0.0)
    return dw.reshape(m, *k_shape)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def read(mesh_name: str, values: jax.Array, slots: jax.Array, weights: jax.Array):
    """sum_k weights[..., k] * values[slots[..., k]] summed over heads too:
    slots / weights [M, H, k] with M sharded over the data axis, values [N, D]
    row-sharded -> ([M, D] float32, reads dropped). Differentiable in the
    weights; the values' gradient comes from row_grads_owner (one buffer for
    every memory layer)."""
    return _read_fwd(mesh_name, values, slots, weights)[0]


def _read_fwd(mesh_name, values, slots, weights):
    mesh, capacity = get(mesh_name)
    comm = jnp.dtype(_READ[mesh_name][1])
    n_dev = mesh.shape[AXIS]
    f = functools.partial(_read_fwd_local, n_dev=n_dev, capacity=capacity, comm=comm)
    row = P(AXIS)
    out, dropped, res = _shard_map(f, mesh, in_specs=(row, row, P(AXIS, None)),
                                   out_specs=(row, P(), (row, row, row, row, row)))(slots, weights, values)
    return (out, dropped), (weights, res)


def _read_bwd(mesh_name, saved, cot):
    weights, (keep, flat, ids, tok, rows) = saved
    g = cot[0]
    mesh = get(mesh_name)[0]
    comm = jnp.dtype(_READ[mesh_name][1])
    f = functools.partial(_read_bwd_local, n_dev=mesh.shape[AXIS], comm=comm, k_shape=weights.shape[1:])
    row = P(AXIS)
    dw = _shard_map(f, mesh, in_specs=(row, row, row, row, row, row),
                    out_specs=row)(keep, flat, ids, tok, rows, g)
    return None, None, dw.astype(weights.dtype)


read.defvjp(_read_fwd, _read_bwd)


def _row_grads_owner_local(slots_list, weights_list, grads_list, *, rows_per, n_dev, capacity, comm, return_ids):
    """Per device: its own rows' gradient [N/P, D] from every memory layer's
    reads; only requests and (all-gathered) read gradients move. return_ids:
    also the local row ids that received reads ([K], -1 for empty places)."""
    d = grads_list[0].shape[-1]
    all_ids, all_contrib = [], []
    for sl, w, g in zip(slots_list, weights_list, grads_list):
        g = g.reshape(-1, d)  # [m, D]
        m = g.shape[0]
        sl = sl.reshape(m, -1)
        w = jax.lax.stop_gradient(w).reshape(sl.shape)
        cap = bucket_capacity(sl.size, n_dev, capacity)
        _, _, ids, tok, wq = _owner_requests(sl, w, rows_per, n_dev, cap)
        ids, tok, wq = (jax.lax.all_to_all(x, AXIS, 0, 0, tiled=True) for x in (ids, tok, wq))
        gt = _gather_read_grads(g, tok, comm)
        all_ids.append(ids.reshape(-1))
        all_contrib.append((wq[..., None] * gt).reshape(-1, d))
    # One scatter for all memory layers: chained per-layer scatters into the [N/P, D] table were not done in
    # place, each copying the whole table (6.7B-value pool: 3.35 GB per v5e chip, 16 ms per layer).
    ids_all = jnp.concatenate(all_ids)
    g_local = jnp.zeros((rows_per, d), jnp.float32).at[jnp.where(ids_all >= 0, ids_all, rows_per)].add(
        jnp.concatenate(all_contrib), mode="drop")
    return (g_local, ids_all) if return_ids else g_local


def row_grads_owner(mesh_name: str, pool_size: int, slots: List[jax.Array], weights: List[jax.Array],
                    grads: List[jax.Array], return_ids: bool = False):
    """row_grads, computed at the owners (read="owner"). return_ids: also each
    device's local ids of the rows that received reads ([P * K], -1 empty),
    for sparse_rowwise_adam."""
    mesh, capacity = get(mesh_name)
    n_dev = mesh.shape[AXIS]
    f = functools.partial(_row_grads_owner_local, rows_per=pool_size // n_dev, n_dev=n_dev, capacity=capacity,
                          comm=jnp.dtype(_READ[mesh_name][1]), return_ids=return_ids)
    spec = [P(AXIS)] * len(slots)
    out = (P(AXIS, None), P(AXIS)) if return_ids else P(AXIS, None)
    return _shard_map(f, mesh, in_specs=(spec, spec, spec), out_specs=out)(list(slots), list(weights), list(grads))


def sparse_rowwise_adam(mesh_name: str, values, pool_v, g_rows, ids, lr, n, scale, *, b2: float, eps: float,
                        chunk: int = 65536):
    """Row-wise Adam on just the rows read this step, on each device's own rows: values / g_rows [N, D] and
    pool_v [N] sharded by rows, ids from row_grads_owner(return_ids=True). Same update as the masked pass over
    the table (rows with a zero gradient are left alone), without its full-size passes and temporaries: the
    distinct ids are taken in chunks of `chunk` rows (gather the gradient, update, scatter). scale: the
    gradient clipping factor. Returns (values, pool_v, rows updated)."""
    mesh, _ = get(mesh_name)

    def local(values, pool_v, g, ids, lr, n, scale):
        rows_per = values.shape[0]
        r = jnp.sort(jnp.where(ids >= 0, ids, rows_per))
        first = jnp.concatenate([jnp.ones((1,), bool), r[1:] != r[:-1]]) & (r < rows_per)
        u = jnp.where(first, r, rows_per)
        u = jnp.pad(u, (0, (-u.shape[0]) % chunk), constant_values=rows_per)

        def body(c, carry):
            values, pool_v, count = carry
            uc = jax.lax.dynamic_slice(u, (c * chunk,), (chunk,))
            ui = jnp.minimum(uc, rows_per - 1)
            gc = jnp.take(g, ui, axis=0) * scale
            sq = jnp.sum(gc * gc, axis=-1)
            ok = (uc < rows_per) & (sq > 0)
            uc = jnp.where(ok, uc, rows_per)
            v_new = b2 * jnp.take(pool_v, ui) + (1 - b2) * sq / g.shape[1]
            step = lr / (jnp.sqrt(v_new / (1 - b2**n)) + eps)
            values = values.at[uc].add(-step[:, None] * gc, mode="drop")
            pool_v = pool_v.at[uc].set(v_new, mode="drop")
            return values, pool_v, count + jnp.sum(ok)

        values, pool_v, count = jax.lax.fori_loop(0, u.shape[0] // chunk, body, (values, pool_v, jnp.int32(0)))
        return values, pool_v, count.reshape(1)

    rows, vec, rep = P(AXIS, None), P(AXIS), P()
    values, pool_v, count = _shard_map(local, mesh, (rows, vec, rows, vec, rep, rep, rep), (rows, vec, vec))(
        values, pool_v, g_rows, ids, jnp.asarray(lr, jnp.float32), jnp.asarray(n, jnp.float32),
        jnp.asarray(scale, jnp.float32))
    return values, pool_v, jnp.sum(count)
