"""Slab pool (ModelConfig.slab_slabs): a memory table read with dense matmuls only, no per-row gathers or scatters.

The table is S slabs of R rows, each row a key (d_key) and a value (d_value), shared by every memory layer. A
token picks its top-k slabs with a softmax router over the S slabs. Tokens are dispatched to their slabs like MoE
tokens are to experts: sorted by slab into a [S, C, d_key] buffer, C = capacity per slab; a pick past a full slab is
dropped. Inside each picked slab a token attends over all R rows: softmax(q K_s^T / sqrt(d_key)) V_s.

So every step reads each slab once, contiguously, and does batched matmuls; the backward is matmuls into the
slabs too. On TPU that replaces ~1M random row reads (and a scatter-add of their gradients) per memory layer per
step, which cost a fixed ~15-20 ns each on the scalar core, by one pass over the table. Each token also uses
k * R rows (vs heads * top_k rows in memory.MemoryPool), and every row of a picked slab learns from each token in it.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn


def _pick(probs: jax.Array, ids: jax.Array) -> jax.Array:
    """probs [n, S], ids [n, k] -> probs at ids [n, k], as a masked sum over S: elementwise work XLA fuses, where
    take_along_axis is a per-element gather forward and a scatter backward (v5e, 16k x 512: 1.3 + 1.1 ms)."""
    hit = jax.lax.broadcasted_iota(jnp.int32, (1, 1, probs.shape[-1]), 2) == ids[..., None]
    return jnp.sum(jnp.where(hit, probs[:, None, :], 0.0), axis=-1)


# searchsorted of the S + 1 slab bounds in the sorted ids: "sort" (one sort of both) or JAX's default "scan"
_SEARCH = os.environ.get("MEMPOOL_SLAB_SEARCH", "scan")  # v6e: scan 1 ms/step faster


def _use_kernel() -> bool:
    """The fused slab kernel (slab_kernel.py) on TPU; MEMPOOL_SLAB_KERNEL=0 for the XLA einsums."""
    return jax.default_backend() == "tpu" and os.environ.get("MEMPOOL_SLAB_KERNEL", "1") == "1"


def dispatch(slab_ids: jax.Array, slabs: int, capacity: int):
    """slab_ids [A] (one per assignment) -> the partial bijection between assignments and the [slabs * capacity]
    buffer, both ways: (dest [A] slot of each assignment, keep [A]; src [slabs * capacity] assignment of each slot,
    filled [slabs * capacity]; picks per slab [slabs]). Assignments keep their order within a slab, so earlier
    tokens win. Sorts and gathers only (no scatter)."""
    a = slab_ids.shape[0]
    ar = jnp.arange(a, dtype=jnp.int32)
    slab_ids = slab_ids.astype(jnp.int32)
    sorted_ids, order = jax.lax.sort((slab_ids, ar), num_keys=1, is_stable=True)
    starts = jnp.searchsorted(sorted_ids, jnp.arange(slabs, dtype=jnp.int32), side="left", method="compare_all")
    counts = jnp.diff(jnp.append(starts, a))
    # rank within its slab, back in assignment order (a second sort inverts the permutation; v5e, 131k
    # assignments: 2.7 ms for this function vs 3.6 with argsort + scan searchsorted)
    _, pos = jax.lax.sort((order, ar - starts[sorted_ids]), num_keys=1)
    keep = pos < capacity
    dest = jnp.where(keep, slab_ids * capacity + pos, 0)
    c = jnp.arange(capacity)
    src = order[jnp.minimum(starts[:, None] + c, a - 1)].reshape(-1)
    filled = (c < counts[:, None]).reshape(-1)
    return dest, keep, src, filled, counts


@jax.custom_vjp
def _move(x, idx, valid, inv_idx, inv_valid):
    """y[i] = x[idx[i]] where valid[i], else 0, for a partial bijection idx (inv_idx its inverse on inv_valid).
    The gradient is the inverse gather dx[j] = dy[inv_idx[j]], not the scatter-add autodiff would emit: TPUs
    pay a fixed cost per scattered row."""
    return jnp.where(valid[:, None], x[idx], 0)


def _move_fwd(x, idx, valid, inv_idx, inv_valid):
    return _move(x, idx, valid, inv_idx, inv_valid), (idx, valid, inv_idx, inv_valid)


def _move_bwd(res, dy):
    idx, valid, inv_idx, inv_valid = res
    return jnp.where(inv_valid[:, None], dy[inv_idx], 0), None, None, None, None


_move.defvjp(_move_fwd, _move_bwd)


def _local_read(q, ids, keys, values, capacity_factor, dropless, dtype, valid=None):
    """One device's read of its slabs: q [A, dk] (one row per assignment), ids [A] slab ids into keys [S, dk, R] /
    values [S, R, dv]. valid [A] (owner side of _owner_read): False rows are empty requests, kept out of every
    slab. Returns (out [A, dv] float32, zero where dropped or not valid; keep [A]; picks per slab [S])."""
    S = keys.shape[0]
    A = ids.shape[0]
    bins = S if valid is None else S + 1  # empty requests go to an extra bin that is never read
    if valid is not None:
        ids = jnp.where(valid, ids, S)
    scale = keys.shape[1] ** -0.5
    if dropless and _use_kernel() and dtype == jnp.bfloat16:
        from .slab_kernel import ragged_plan, slab_attend_ragged
        T = int(os.environ.get("MEMPOOL_SLAB_TILE", "256"))  # query rows per kernel step (v6e: 256 best)
        slots = math.ceil(A / S * capacity_factor / T) * T
        if os.environ.get("MEMPOOL_SLAB_TILES", "1") == "1":
            # the compact tile grid (slab_kernel.slab_attend_tiles): only tiles that hold queries are grid steps
            from .slab_kernel import ragged_tile_plan, slab_attend_tiles
            inv, tables, total, NT, dest, keep, counts = ragged_tile_plan(ids, bins, S, slots, T)
            if valid is not None:
                keep = keep & valid
            o = slab_attend_tiles(q, inv, tables, total, dest, keep, keys, values, scale, T, NT)
            return o.astype(jnp.float32), keep, counts[:S]
        inv, starts16, cnt, dest, keep, counts = ragged_plan(ids, bins, slots, T)
        if valid is not None:
            keep = keep & valid
        # unused rows read spread-out places, not one shared row: a gather with many reads of one row is several
        # times slower (v6e, 163k rows with 22% on row 0: 2.07 vs 0.33 ms); their values are masked out
        dest = jnp.where(keep, dest, jnp.arange(A, dtype=dest.dtype) % (S * slots))
        o = slab_attend_ragged(q, inv, starts16, cnt, dest, keep, keys, values, scale, T, slots // T)
        return o.astype(jnp.float32), keep, counts[:S]
    cap = math.ceil(A / S * capacity_factor / 16) * 16  # bf16 sublane tiles (slab_kernel)
    dest, keep, src, filled, counts = dispatch(ids, bins, cap)
    if valid is not None:
        keep = keep & valid
    buf = _move(q, src, filled, dest, keep).reshape(bins, cap, -1)[:S]
    if _use_kernel() and dtype == jnp.bfloat16:
        from .slab_kernel import slab_attend
        o = slab_attend(buf, keys, values, scale)
    else:
        scores = jnp.einsum("scd,sdr->scr", buf, keys.astype(dtype)).astype(jnp.float32)
        p = jax.nn.softmax(scores * scale, axis=-1)
        o = jnp.einsum("scr,srv->scv", p.astype(dtype), values.astype(dtype))
    o = o.reshape(S * cap, -1)
    if bins > S:
        o = jnp.concatenate([o, jnp.zeros(((bins - S) * cap, o.shape[1]), o.dtype)])
    o = _move(o, dest, keep, src, filled).astype(jnp.float32)
    return o, keep, counts[:S]


def _replicated_read(mesh_name, q, ids, keys, values, capacity_factor, dropless, dtype):
    """Data parallelism with the whole table on every device: each device reads for its own tokens (a Pallas
    kernel can't be partitioned automatically). The table's gradient is summed over the devices (psum)."""
    from jax.sharding import PartitionSpec as P

    from . import sharded_pool

    mesh = sharded_pool.get(mesh_name)[0]
    ax = sharded_pool.AXIS

    def local(q, ids, keys, values):
        o, keep, counts = _local_read(q, ids, _summed_grad(keys, ax), _summed_grad(values, ax), capacity_factor,
                                      dropless, dtype)
        return o, keep, jax.lax.psum(counts, ax), jax.lax.pmean(1.0 - jnp.mean(keep), ax)

    return sharded_pool._shard_map(local, mesh, (P(ax, None), P(ax), P(), P()),
                                   (P(ax, None), P(ax), P(), P()))(q, ids, keys, values)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _summed_grad(x, axis):
    """Identity whose gradient is summed over the mesh axis: the backward of a replicated input in a shard_map
    without replication checks would otherwise leave each device with only its own share."""
    return x


def _summed_grad_fwd(x, axis):
    return x, None


def _summed_grad_bwd(axis, _, g):
    return (jax.lax.psum(g, axis),)


_summed_grad.defvjp(_summed_grad_fwd, _summed_grad_bwd)


def _owner_read(mesh_name, q, ids, keys, values, capacity_factor, dropless, dtype):
    """The read with the table sharded by slab over the data axis: each device buckets its assignments by the
    device that owns their slab, one all_to_all sends them there, the owner reads its own slabs for all of them
    (_local_read), and a second all_to_all brings the outputs back. The table's gradients stay on their owner (no
    all-reduce of a table-sized gradient). q [A, dk], ids [A] sharded over the batch; keys / values sharded by
    slab. Returns (out [A, dv], keep [A], picks per slab [S] (all devices), dropped share)."""
    from jax.sharding import PartitionSpec as P

    from . import sharded_pool

    mesh, pair_capacity = sharded_pool.get(mesh_name)
    D = mesh.shape[sharded_pool.AXIS]
    S = keys.shape[0] * (sharded_pool.MANUAL or 1)  # (in the trainer's manual region the keys are this device's slabs)
    S_loc = S // D

    def local(q, ids, keys, values):
        A = ids.shape[0]
        cap = math.ceil(A / D * pair_capacity / 16) * 16
        # sorted by global slab id = grouped by owner (owner = id // S_loc): each owner's send buffer is a contiguous
        # run of the sorted list (slices, not gathers), and the per-slab counts are binary searches (not a scatter)
        ar = jnp.arange(A, dtype=jnp.int32)
        sid, order = jax.lax.sort((ids.astype(jnp.int32), ar), num_keys=1, is_stable=True)
        bounds = jnp.searchsorted(sid, jnp.arange(S + 1, dtype=jnp.int32), side="left", method=_SEARCH)  # [S + 1], last = A
        slab_counts = jnp.diff(bounds).astype(jnp.float32)
        starts = bounds[::S_loc][:D]  # first row of each owner's run
        n_own = jnp.diff(bounds[::S_loc]).astype(jnp.int32)  # rows per owner
        owner_s = sid // S_loc
        rank = ar - jnp.sum(jnp.where(owner_s[:, None] == jnp.arange(D), starts[None, :], 0), axis=1)
        _, rank_a = jax.lax.sort((order, rank), num_keys=1)  # back in assignment order
        keep = rank_a < cap
        dest = jnp.where(keep, (ids // S_loc) * cap + rank_a, ar % (D * cap))  # unused: spread (see _local_read)
        c = jnp.arange(cap)
        pad = lambda x: jnp.concatenate([x, jnp.zeros((cap,), x.dtype)])
        runs = lambda x: jnp.stack([jax.lax.dynamic_slice(pad(x), (starts[o],), (cap,)) for o in range(D)]).reshape(-1)
        filled = (c[None, :] < n_own[:, None]).reshape(-1)
        src = jnp.where(filled, runs(order), jnp.arange(D * cap, dtype=jnp.int32) % A)  # empty places: spread
        send_q = _move(q, src, filled, dest, keep).reshape(D, cap, -1)
        send_id = jnp.where(filled, runs(sid) % S_loc, -1).reshape(D, cap)  # -1: an empty place
        recv_q = jax.lax.all_to_all(send_q, sharded_pool.AXIS, 0, 0, tiled=True).reshape(D * cap, -1)
        recv_id = jax.lax.all_to_all(send_id, sharded_pool.AXIS, 0, 0, tiled=True).reshape(D * cap)
        recv_ok = recv_id >= 0
        o, kept, _ = _local_read(recv_q, jnp.maximum(recv_id, 0), keys, values, capacity_factor, dropless, dtype,
                                 valid=recv_ok)
        # a request the owner dropped comes back as zeros, so only the count of drops is needed here
        back = jax.lax.all_to_all(o.astype(dtype).reshape(D, cap, -1), sharded_pool.AXIS, 0, 0, tiled=True)
        out = _move(back.reshape(D * cap, -1), dest, keep, src, filled).astype(jnp.float32)
        out = jnp.where(keep[:, None], out, 0.0)
        counts = jax.lax.psum(slab_counts, sharded_pool.AXIS)
        lost = jnp.sum(~keep) + jnp.sum(recv_ok & ~kept)  # past the pair room, past the owner's slab room
        dropped = jax.lax.psum(lost.astype(jnp.float32), sharded_pool.AXIS) / (A * D)
        return out, keep, counts, dropped

    ax = sharded_pool.AXIS
    return sharded_pool._shard_map(local, mesh, (P(ax, None), P(ax), P(ax, None, None), P(ax, None, None)),
                                   (P(ax, None), P(ax), P(), P()))(q, ids, keys, values)


class SlabTable(nn.Module):
    """The table: keys [S, d_key, R] (stored transposed: a 32-wide minor dim pads to 128 TPU lanes, 4x the bytes
    in every pass over the table) and values [S, R, d_value]."""

    slabs: int
    rows: int
    d_key: int
    d_value: int
    capacity_factor: float = 1.25
    # pick slabs with lax.approx_max_k (TPU: 0.7 vs 1.5 ms at top-8, 1.5 vs 5.0 at top-16, 16k tokens x 1,024
    # slabs); a few picks may differ from the exact top-k
    approx_top_k: bool = False
    # TPU kernel only: the dropless read (slab_kernel.slab_attend_ragged). Queries go to the kernel sorted by slab
    # with no padded [S, capacity] buffer, and tiles past a slab's picks are skipped, so capacity_factor only bounds
    # the work per slab (picks past it are still dropped); use ~4
    dropless: bool = False
    # pick slabs by router logits + a per-slab bias that only balances the load (DeepSeek-V3's loss-free
    # balancing); the trainer moves it by TrainConfig.slab_bias_rate per step, against the slab's load. The read
    # weights stay the router's probabilities.
    balance_bias: bool = True
    param_dtype: jnp.dtype = jnp.float32  # keys and values (the bias stays float32)
    dtype: jnp.dtype = jnp.float32  # compute dtype of the slab matmuls
    # a sharded_pool.register name: the table is sharded by slab over that mesh's data axis, and each device reads
    # its own slabs for every device's tokens (_owner_read); "" = one device / replicated table
    mesh: str = ""
    # the switch-style balance loss (needs a softmax over all S slabs per token); off: the bias alone balances
    balance_loss: bool = True
    dp_mesh: str = ""  # data parallelism with replicated tables: each device reads for its own tokens (shard_map)

    def setup(self):
        from . import sharded_pool

        # inside the trainer's manual region (sharded_pool.MANUAL) a sharded table is this device's slabs only
        own = self.slabs // sharded_pool.MANUAL if self.mesh and sharded_pool.MANUAL else self.slabs
        self.keys = self.param("keys", nn.initializers.normal(1.0), (own, self.d_key, self.rows), self.param_dtype)
        self.values = self.param("values", nn.initializers.normal(self.d_value**-0.5),
                                 (own, self.rows, self.d_value), self.param_dtype)
        if self.balance_bias:
            self.bias = self.param("bias", nn.initializers.zeros, (self.slabs,))

    def __call__(self, router_logits, queries: jax.Array, top_k: int, router=None):
        """router_logits [n, S], queries [n, d_key] -> (read [n, d_value] float32, balance loss, dropped share,
        picks per slab [S]). router: (h [n, d], w [d, S]) in place of router_logits: the fused TPU router
        (slab_router_pallas), which never writes the [n, S] logits to HBM."""
        if router is not None:
            from .slab_router_pallas import slab_route

            h, w = router
            n, S = h.shape[0], w.shape[1]
            bias = jax.lax.stop_gradient(self.bias) if self.balance_bias else jnp.zeros((S,), jnp.float32)
            with jax.named_scope("router"):
                ids, picked, p_sum = slab_route(h, w, bias, top_k, self.dp_mesh)
            return self._read(ids, picked, queries, top_k, n, S, lambda n_all: p_sum / n_all)
        n, S = router_logits.shape
        logits = router_logits.astype(jnp.float32)
        with jax.named_scope("router"):
            if self.balance_bias:
                sel = logits + jax.lax.stop_gradient(self.bias)
                _, ids = (jax.lax.approx_max_k(sel, top_k, recall_target=0.95) if self.approx_top_k
                          else jax.lax.top_k(sel, top_k))
                picked = _pick(logits, ids)
            else:
                picked, ids = jax.lax.top_k(logits, top_k)  # [n, k]
        return self._read(ids, picked, queries, top_k, n, S,
                          lambda n_all: (jax.nn.softmax(logits, -1).sum(0) / n_all if n_all != n
                                         else jax.nn.softmax(logits, -1).mean(0)))

    def _read(self, ids, picked, queries, top_k, n, S, mean_probs):
        """The read for picked slabs ids [n, k] with clean router logits picked [n, k]; mean_probs() -> [S] mean
        router probability per slab (the balance loss); it takes the token count the mean is over."""
        # the router probabilities of the picks, renormalised over them: p_i / sum_k p_k = softmax of the picked
        # logits (the full softmax's normaliser cancels), so no pass over all S slabs is needed here
        w = jax.nn.softmax(picked, -1)
        flat = ids.reshape(-1)  # assignments are token-major
        q = jnp.repeat(queries.astype(self.dtype), top_k, axis=0)  # [n * k, d_key], backward: a sum over k
        if self.mesh:
            o, keep, counts, dropped = _owner_read(self.mesh, q, flat, self.keys, self.values,
                                                   self.capacity_factor, self.dropless, self.dtype)
        elif self.dp_mesh:
            o, keep, counts, dropped = _replicated_read(self.dp_mesh, q, flat, self.keys, self.values,
                                                        self.capacity_factor, self.dropless, self.dtype)
        else:
            o, keep, counts = _local_read(q, flat, self.keys, self.values, self.capacity_factor, self.dropless,
                                          self.dtype)
            dropped = 1.0 - jnp.mean(keep)
        read = jnp.sum(o.reshape(n, top_k, -1) * w[..., None], axis=1)
        counts = counts.astype(jnp.float32)
        if self.balance_loss:
            from . import sharded_pool

            # inside the trainer's manual region (sharded_pool.MANUAL) n tokens are this device's and mean_probs() sums
            # this device's router probabilities over the global count: the sum over the devices is the global loss
            n_all = n * (sharded_pool.MANUAL or 1)
            balance = S * jnp.sum(counts / (n_all * top_k) * mean_probs(n_all))
        else:
            balance = jnp.zeros((), jnp.float32)
        return read, balance, dropped, counts
