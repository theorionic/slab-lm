"""Training on several hosts (a TPU pod slice: one process per host, all running the same command).

The train step already runs on one global device mesh (jit + shard_map over every chip), so it needs no change.
What differs with more than one process is everything around it:

  start        jax.distributed.initialize() before any other JAX call (initialize())
  data in      every process builds the same global batch from the same seed; put() turns a host array into a
               global array, each process copying only the rows of its own chips. A token stream instead gives
               each process its own share (data.StreamingTokenDataset, host_count > 1): it builds only its rows
               of the global batch and put_local_rows() places them on its chips (no host holds the full batch)
  data out     a sharded array has rows on other hosts: to_host() gathers it in row chunks (each chunk
               replicated for a moment, so a pool table is never whole on one chip); only the main process
               keeps the copy
  decisions    stop (deadline / signal) and "skip this checkpoint, the last one is still writing" must be the
               same on every process, or one process leaves a collective the others are waiting in (agree())
  files        only the main process writes logs and final weights. A single-file checkpoint is gathered to
               and written by the main process; a sharded one (sharded_ckpt, gs://) is written by every
               process, each its own shards. Every process reads the checkpoint when resuming, so it must be
               on storage every host sees (gs://, or copied to each host)

With one process every function here is the plain single-host call, so single-host runs are unchanged.

Multislice (several TPU slices joined over the data-centre network, DCN; make_mesh): the mesh gets a second, outer
axis "dcn" (one entry per slice) next to "data" (the chips of one slice). Everything that is sharded or
exchanged today (FSDP weights, slab tables and their all-to-all, the Pallas kernels' shard_maps) uses "data"
only, so it stays inside a slice on the fast ICI links; across slices the run is pure data parallelism: the
weights and optimizer state are replicated over "dcn", the batch is split over ("dcn", "data"), and per_slice()
runs a function on each slice's share of the batch, after which the gradients are averaged over DCN once per
optimizer step. Processes are numbered across slices (slice 0's hosts first), so the functions above (data,
gathers, agree) work unchanged with process_count() = slices x hosts per slice.
"""

from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
import numpy as np

_MESH = None  # the training mesh (set by train.run), used to build the replicated sharding of gathers


def initialize(coordinator: str | None = None, num_processes: int | None = None,
               process_id: int | None = None) -> None:
    """Join the other processes. On a Cloud TPU pod slice no arguments are needed (JAX finds the other
    workers); elsewhere pass the coordinator "host:port", the number of processes and this process's id.
    On CPU the collectives between processes go through gloo."""
    if jax.config.jax_platforms and "cpu" in jax.config.jax_platforms:
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
    # explicit values from the environment when no argument is given: multislice over SEPARATE TPU nodes (separate queued
    # resources), where nothing tells JAX about the other slice (scripts/megascale_env.sh sets them; unset: no change)
    if coordinator is None and num_processes is None and process_id is None and os.environ.get("MP_JAX_COORDINATOR"):
        coordinator = os.environ["MP_JAX_COORDINATOR"]
        num_processes = int(os.environ["MP_NUM_PROCESSES"])
        process_id = int(os.environ["MP_PROCESS_ID"])
    kwargs = {k: v for k, v in (("coordinator_address", coordinator), ("num_processes", num_processes),
                                ("process_id", process_id)) if v is not None}
    jax.distributed.initialize(**kwargs)


def multi() -> bool:
    return jax.process_count() > 1


def is_main() -> bool:
    return jax.process_index() == 0


DCN = "dcn"  # the mesh axis across slices (multislice runs only)


def slice_count(devices=None) -> int:
    """Number of TPU slices the devices belong to (1 off TPU, or on one slice)."""
    devices = jax.devices() if devices is None else devices
    return len({int(getattr(d, "slice_index", 0) or 0) for d in devices})


def make_mesh(multislice: str = "auto"):
    """The training mesh over every device.

    One slice (or multislice "off"): Mesh(jax.devices(), ("data",)), exactly the mesh of single-slice runs.
    Several slices ("auto" and the devices report more than one slice_index): a ("dcn", "data") mesh of
    [slices, chips per slice] from mesh_utils.create_hybrid_device_mesh, which orders each slice's chips by its
    ICI topology. An integer N > 1 splits the devices into N groups as if they were slices (whole processes per
    group, in process order): for tests on CPU or on a single real slice."""
    from jax.sharding import Mesh

    devices = jax.devices()
    mode = str(multislice).strip().lower()
    if mode == "off":
        n = 1
    elif mode == "auto":
        n = slice_count(devices)
    else:
        try:
            n = int(mode)
        except ValueError:
            raise ValueError(f"multislice must be auto, off or a number of slices, not {multislice!r}") from None
    if n <= 1:
        return Mesh(np.array(devices), ("data",))
    if len(devices) % n:
        raise ValueError(f"{len(devices)} devices do not split into {n} slices")
    per = len(devices) // n
    if mode == "auto":
        from jax.experimental import mesh_utils

        grid = mesh_utils.create_hybrid_device_mesh((1, per), (n, 1), devices)  # [slices, chips per slice]
    else:
        grid = np.array(sorted(devices, key=lambda d: (d.process_index, d.id))).reshape(n, per)
    return Mesh(grid, (DCN, "data"))


def is_multislice(mesh) -> bool:
    return mesh is not None and DCN in mesh.axis_names


def per_slice(f, mesh, in_specs, out_specs):
    """shard_map over the "dcn" axis only: f runs once per slice on that slice's part of each argument (specs
    name only "dcn"; inside, "data" is still sharded automatically, and the model's own shard_maps over "data"
    nest inside it: sharded_pool._shard_map). Collectives over DCN (lax.pmean(x, "dcn")) are explicit."""
    import inspect

    try:
        from jax import shard_map
    except ImportError:  # older JAX
        from jax.experimental.shard_map import shard_map
    params = inspect.signature(shard_map).parameters
    kw = {"check_vma" if "check_vma" in params else "check_rep": False}
    if "axis_names" in params:
        kw["axis_names"] = {DCN}
    else:  # older JAX names the axes left automatic instead
        kw["auto"] = frozenset(mesh.axis_names) - {DCN}
    return shard_map(f, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **kw)


def _inside_slice(mesh):
    """The mesh a shard_map over "data" must name: inside per_slice (the "dcn" axis already manual) JAX wants the
    context's abstract mesh, not the concrete one; anywhere else the mesh itself."""
    if DCN not in getattr(mesh, "axis_names", ()):
        return mesh
    try:
        ctx = jax.sharding.get_abstract_mesh()
    except AttributeError:  # older JAX
        return mesh
    return ctx if DCN in getattr(ctx, "manual_axes", ()) else mesh


def enable_nested_shard_maps() -> None:
    """Let the model's per-device shard_maps (every kernel and collective over "data" goes through
    sharded_pool._shard_map) run inside per_slice. Installed only when a multislice mesh is built (Trainer), so
    single-slice runs never see it; idempotent."""
    from . import sharded_pool

    base = sharded_pool._shard_map
    if getattr(base, "_multislice", False):
        return

    def nested(f, mesh, in_specs, out_specs):
        return base(f, _inside_slice(mesh), in_specs, out_specs)

    nested._multislice = True
    sharded_pool._shard_map = nested


def set_mesh(mesh) -> None:
    global _MESH
    _MESH = mesh


def put(x, sharding):
    """Host array (the same on every process) -> global array with `sharding`."""
    if not multi() or (isinstance(x, jax.Array) and not x.is_fully_addressable):  # already global: reshard
        return jax.device_put(x, sharding)
    x = np.asarray(x)
    return jax.make_array_from_callback(x.shape, sharding, lambda idx: x[idx])


def put_local_rows(x, sharding):
    """This process's rows of a batch -> the global array of process_count() times as many rows, sharded by
    rows over a 1-D mesh. Each local device gets the next slice of the local rows, in the order of the rows it
    owns, so the result is right whatever the order of the mesh's devices; which global rows hold which
    host's data doesn't matter for a mean over the batch. One process: jax.device_put of the batch."""
    if not multi():
        return jax.device_put(x, sharding)
    x = np.asarray(x)
    gshape = (x.shape[0] * jax.process_count(),) + x.shape[1:]
    idx = sharding.addressable_devices_indices_map(gshape)
    starts = sorted({(s[0].start or 0, s[0].stop if s[0].stop is not None else gshape[0]) for s in idx.values()})
    if sum(b - a for a, b in starts) != x.shape[0]:
        raise ValueError(f"{x.shape[0]} local rows don't match the {len(starts)} row slices of this process")
    offset, at = {}, 0
    for a, b in starts:
        offset[a] = at
        at += b - a
    arrays = []
    for d, s in idx.items():
        a = s[0].start or 0
        n = (s[0].stop if s[0].stop is not None else gshape[0]) - a
        arrays.append(jax.device_put(x[offset[a]:offset[a] + n], d))
    return jax.make_array_from_single_device_arrays(gshape, sharding, arrays)


def allgather_json(obj) -> list:
    """Every process's JSON-serialisable `obj`, in process order, on every process (e.g. each host's position
    in its share of the token stream, for the checkpoint)."""
    if not multi():
        return [obj]
    import json

    from jax.experimental import multihost_utils

    raw = np.frombuffer(json.dumps(obj).encode(), np.uint8)
    n = np.asarray(multihost_utils.process_allgather(np.array([raw.size], np.int32))).reshape(-1)
    buf = np.zeros(int(n.max()), np.uint8)
    buf[:raw.size] = raw
    every = np.asarray(multihost_utils.process_allgather(buf)).reshape(len(n), -1)
    return [json.loads(every[i, :n[i]].tobytes()) for i in range(len(n))]


def global_key(key):
    """A PRNG key made on this host -> the same key as a replicated global array (jit inputs must be global
    when the computation spans hosts)."""
    if not multi():
        return key
    return put(np.asarray(key), _replicated())


def put_tree(tree, sharding):
    return jax.tree_util.tree_map(lambda x: put(x, sharding), tree)


@functools.lru_cache(maxsize=None)
def _chunk_fn(rows: int, sharding):
    # The replicated layout is asked for inside the function, not with out_shardings: on a real multi-host TPU slice
    # (v5litepod-16, jax 0.12.0.1, 2026-11-13) out_shardings=replicated on this dynamic slice of a row-sharded array
    # fails with "Unexpected XLA sharding override" (XLA keeps the input's row sharding), for every shape; the
    # constraint gives the same replicated chunk (checked on that slice) and is the same on one host.
    return jax.jit(lambda a, i: jax.lax.with_sharding_constraint(jax.lax.dynamic_slice_in_dim(a, i, rows, 0), sharding))


def _replicated():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    mesh = _MESH if _MESH is not None else Mesh(np.array(jax.devices()), ("data",))
    return NamedSharding(mesh, PartitionSpec())


def gather(x, keep: bool = True, chunk_bytes: int = 256 << 20):
    """numpy copy of a global array. Every process must call it (sharded arrays are gathered with
    collectives); with keep=False the copy is not kept (returns None) on this process."""
    if not isinstance(x, jax.Array):
        return x
    if x.is_fully_addressable:
        return np.asarray(x) if keep else None
    if x.is_fully_replicated:
        return np.asarray(x.addressable_data(0)) if keep else None
    if x.ndim == 0:
        x = x.reshape(1)
        out = gather(x, keep, chunk_bytes)
        return out[0] if keep else None
    n = x.shape[0]
    row_bytes = max(1, x.nbytes // n)
    rows = int(min(n, max(1, chunk_bytes // row_bytes)))
    fn = _chunk_fn(rows, _replicated())
    out = np.empty(x.shape, x.dtype) if keep else None
    for i in range(0, n, rows):
        start = min(i, n - rows)  # the last chunk is shifted back to stay `rows` long (one compiled shape)
        c = fn(x, jnp.int32(start))
        if not c.is_fully_replicated:  # never seen; addressable_data(0) would then be only part of the chunk
            c = jax.device_put(c, _replicated())
        if keep:
            out[start:start + rows] = np.asarray(c.addressable_data(0))
        del c
    return out


def to_host(tree, keep: bool = True):
    """jax.device_get for global arrays (see gather). keep=False on the processes that don't need the copy."""
    return jax.tree_util.tree_map(lambda x: gather(x, keep), tree)


def agree(value: int) -> int:
    """The largest of every process's value (e.g. 1 = "stop now"): the same answer on every process."""
    if not multi():
        return int(value)
    from jax.experimental import multihost_utils

    return int(np.max(multihost_utils.process_allgather(np.array([int(value)], np.int32))))


def from_main(value: int) -> int:
    """The main process's value, on every process."""
    if not multi():
        return int(value)
    from jax.experimental import multihost_utils

    return int(multihost_utils.broadcast_one_to_all(np.array(int(value), np.int32)))


def quiet_workers() -> None:
    """Console output of processes other than the main one goes to /dev/null (errors still show)."""
    if multi() and not is_main():
        import sys

        sys.stdout = open(os.devnull, "w")
