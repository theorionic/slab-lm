"""perfdebug: ONE flag turns a short training run into a performance + kernel debugging session.

    MP_DEBUG=1 python -m memory_pool_model.train ... --steps 60        (or: ... --debug)
    on a pod: POD_ENV_EXTRA="MP_DEBUG=1" scripts/main_run_2026_11.sh run ...  (a DEDICATED slice; not `supervise`)   (-> ~/pod_env on every host)

It is a mode for SHORT DEDICATED runs (not the live long run). OFF (the default) costs nothing: the kernel decorator
returns the function itself, no hook runs, no host sync is added, no file is written.

Options (environment; --debug just sets MP_DEBUG=1):
    MP_DEBUG        1 = on
    MP_DEBUG_DIR    output directory (default /dev/shm/mp_debug)
    MP_DEBUG_WARMUP steps run normally before the measured window (default 20; the first one compiles)
    MP_DEBUG_STEPS  steps in the measured window (default 10)
    (a debug run always stops after the report with exit code 0; it never writes a checkpoint, final params, metrics or
    samples next to --save (it may resume FROM it); its log goes to MP_DEBUG_DIR/metrics.jsonl; stream shards are kept)
    MP_DEBUG_REPS   repetitions of every kernel micro-benchmark (default 20)

The window steps run synchronously (block_until_ready after every step, so the device time of one step is
measured); the run is then slower than a normal one in those steps only. Eval, checkpoints and samples are switched
off. One debug run writes MP_DEBUG_DIR/report.md and report.json (read report.md: it ends with a ranked list of hints)
plus raw artifacts:
    hlo_optimized.txt          optimized HLO of the jitted train step
    trace/                     jax.profiler trace of the window (process 0 only): `tensorboard --logdir` / xprof / Perfetto
    memory.prof                device memory profile (process 0): `pprof -http=: memory.prof`
    kernel_signatures.json     every (shape, dtype, static args) a registered kernel was traced with; replayed by the CLI
    report.json                all numbers of the report

The report has, in this order:
  1. Compiled step: compile time, XLA cost_analysis (flops, bytes accessed, transcendentals) and memory_analysis
     (argument / output / temp / code sizes), XLA FLOPs per token against the model's own flops_per_token (train.py's
     MFU formula: under- or over-counting?), arithmetic intensity against the chip's ridge point, compute- or
     memory-bound verdict. Caveats stated next to the numbers: cost_analysis is per device; Pallas custom calls count
     0 FLOPs unless they carry a CostEstimate; a while / scan body (grad_accum, lax.map) may be counted once.
  2. Step timing of the window: data wait (host), dispatch, device time, tokens/s, MFU (model formula), "XLA MFU"
     (cost_analysis FLOPs), achieved HBM GB/s.
  3. Profiler trace summary (the same code runs offline: `summarize`): device time per op category (matmul, each
     collective kind and how much of its in-flight time overlaps compute, each Pallas kernel by name, copies /
     transposes, other fusions, idle gaps), top 25 ops, time per jax.named_scope (embed, attention, ffn, slab, router,
     pool, ce, optimizer; added in model.py / train.py / slab_pool.py / memory.py), forward vs backward.
  4. Recompiles (count + argument shapes of each, from jax_log_compiles / jax_explain_cache_misses and
     jax.monitoring) and peak HBM per local device (device.memory_stats()).
  5. Kernel registry micro-benchmarks (below).
  6. Hints: a ranked list of the biggest time sinks with a rule-based hint each.

Kernel registry. perfdebug.kernel(name, reference=None, flops=None) decorates the public entry point of a Pallas
kernel (or any jnp function). In debug mode every call (trace) records its signature: shapes, dtypes and static
arguments. At the end of the window, on process 0 ONLY and on ONE local device with single-device arrays (never
global or sharded arrays: that can hang a multihost job), each recorded signature is replayed with random inputs:
the kernel against its reference (median time of N reps, each compiled separately; forward and forward+backward),
max abs / relative error against the reference (the correctness check: is the kernel wrong?), FLOPs from the
reference's XLA cost analysis (or a flops hook; Pallas custom calls report none), achieved TFLOP/s and GB/s against the
chip's peak, speedup. References, input builders and comparisons live in kernel_refs.py (copied from the unit tests).
Outside training:

    MP_DEBUG=1 python -m memory_pool_model.perfdebug kernels [--only NAME] [--defaults] [--reps N] [--no-grad]
    python -m memory_pool_model.perfdebug summarize <trace dir> [--hlo hlo_optimized.txt] [--out DIR]
    python -m memory_pool_model.perfdebug peaks                   (the chip table)

Not covered (see docs/perfdebug.md): multi-host traces of other processes, kernels called with global sharded
arrays are benchmarked at the per-device shape the kernel itself saw (or the global shape / device count), the host
pool, and anything before the first window step.
"""

from __future__ import annotations

import argparse
import collections
import functools
import glob
import gzip
import inspect
import json
import logging
import math
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

# jax and numpy are imported lazily where needed: `import memory_pool_model.perfdebug` is cheap, and the pure-python
# parts (trace summary, report) work without a device.

# ------------------------------------------------------------------------------------------------ switch / options
_FALSE = ("", "0", "false", "no", "off")


def enabled() -> bool:
    """MP_DEBUG=1 (read each time: the kernel decorator reads it when a module is imported)."""
    return os.environ.get("MP_DEBUG", "0").strip().lower() not in _FALSE


def enable() -> None:
    """What train.py's --debug does."""
    os.environ["MP_DEBUG"] = "1"


def disable() -> None:
    """train.run on a pod: process 0 said debug is off (this host's environment disagreed)."""
    os.environ["MP_DEBUG"] = "0"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def out_dir() -> str:
    return os.environ.get("MP_DEBUG_DIR", "/dev/shm/mp_debug")


def _jax():
    import jax

    return jax


def _np():
    import numpy as np

    return np


# ------------------------------------------------------------------------------------------------ chip table
# bf16 TFLOP/s per chip (the numbers train.py's MFU uses, background.PEAK_FLOPS), HBM GB/s, HBM GB per chip.
# v4: 275 TFLOP/s is the whole chip (both TensorCores, one JAX device: megacore).
CHIPS = {
    "TPU v4": {"name": "v4", "tflops": 275.0, "hbm_gbps": 1228.0, "hbm_gb": 32.0, "ici_gbps": 300.0},
    "TPU v5 lite": {"name": "v5e", "tflops": 197.0, "hbm_gbps": 819.0, "hbm_gb": 16.0, "ici_gbps": 200.0},
    "TPU v5e": {"name": "v5e", "tflops": 197.0, "hbm_gbps": 819.0, "hbm_gb": 16.0, "ici_gbps": 200.0},
    "TPU v5p": {"name": "v5p", "tflops": 459.0, "hbm_gbps": 2765.0, "hbm_gb": 95.0, "ici_gbps": 600.0},
    "TPU v5": {"name": "v5p", "tflops": 459.0, "hbm_gbps": 2765.0, "hbm_gb": 95.0, "ici_gbps": 600.0},
    "TPU v6 lite": {"name": "v6e", "tflops": 918.0, "hbm_gbps": 1638.0, "hbm_gb": 32.0, "ici_gbps": 448.0},
    "TPU v6e": {"name": "v6e", "tflops": 918.0, "hbm_gbps": 1638.0, "hbm_gb": 32.0, "ici_gbps": 448.0},
}


def chip(device=None) -> Optional[dict]:
    """The peak table entry of a device (default: the first), with its device_kind; None if unknown."""
    try:
        d = device or _jax().devices()[0]
        kind = getattr(d, "device_kind", "")
    except Exception:
        return None
    c = CHIPS.get(kind)
    if c is None:
        return None
    c = dict(c)
    c["device_kind"] = kind
    c["ridge_flops_per_byte"] = c["tflops"] * 1e12 / (c["hbm_gbps"] * 1e9)
    return c


# ------------------------------------------------------------------------------------------------ kernel registry
_LOCK = threading.RLock()  # memory.py probes run in a thread pool and call the decorated functions
_KERNELS: Dict[str, "_Kernel"] = {}
_SIGS: Dict[str, Dict[str, dict]] = {}  # kernel name -> signature key -> record
_TLS = threading.local()


class _Kernel:
    def __init__(self, name, fn, reference, flops, inputs, shard, grad, compare):
        self.name, self.fn = name, fn
        self.reference, self.flops, self.inputs, self.shard, self.grad, self.compare = (
            reference, flops, inputs, shard, grad, compare)
        try:
            self.sig = inspect.signature(fn)
        except (TypeError, ValueError):
            self.sig = None

    def hooks(self) -> dict:
        """reference / inputs / flops / compare / shard / grad: the decorator's own arguments, else kernel_refs.REFS."""
        from . import kernel_refs

        r = dict(kernel_refs.REFS.get(self.name, {}))
        for k in ("reference", "flops", "inputs", "compare", "shard"):
            v = getattr(self, k)
            if v is not None:
                r[k] = v
        if self.grad is not None:
            r["grad"] = self.grad
        return r


def kernel(name: str, reference: Callable | None = None, flops: Callable | None = None, *, inputs=None, shard=None,
           grad: bool | None = None, compare=None):
    """Register a kernel (Pallas entry point or any jnp function) with perfdebug.

    OFF (MP_DEBUG unset): returns the function itself (same object, nothing wrapped). ON: returns a wrapper that
    records the (shape, dtype, static args) signature of every call (traced or eager) and then calls the function.

      reference  f(*same args as the kernel) -> same outputs; default kernel_refs.REFS[name]["reference"]
      flops      f(args: dict) -> forward FLOPs; default: the reference's XLA cost analysis
      inputs     f(args: dict, key) -> args: valid concrete inputs where random ones are not (indices, plans)
      shard      {arg: axis}: arguments split over the data-parallel devices when the call carried a mesh
      grad       False: skip the backward benchmark
      compare    f(kernel_out, ref_out) -> {"max_abs": .., "rel": ..}

    For a custom_vjp function register after `.defvjp(...)`:  f = perfdebug.kernel("f")(f)
    """
    def deco(fn):
        if not enabled():
            return fn
        info = _Kernel(name, fn, reference, flops, inputs, shard, grad, compare)
        with _LOCK:
            _KERNELS[name] = info

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not getattr(_TLS, "inside", False):  # a registered kernel called by a registered kernel: outer only
                _TLS.inside = True
                try:
                    _record(info, args, kwargs)
                except Exception:  # recording must never break a call
                    pass
                try:
                    return fn(*args, **kwargs)
                finally:
                    _TLS.inside = False
            return fn(*args, **kwargs)

        wrapper.__perfdebug_kernel__ = info
        return wrapper

    return deco


def _is_array(v) -> bool:
    return hasattr(v, "shape") and hasattr(v, "dtype") and not isinstance(v, type)


def _spec(name: str, v) -> dict:
    np = _np()
    if _is_array(v):
        try:
            return {"kind": "array", "shape": [int(s) for s in v.shape], "dtype": str(np.dtype(v.dtype))}
        except TypeError:  # e.g. a PRNG key array
            return {"kind": "opaque", "type": type(v).__name__}
    if v is None or isinstance(v, (bool, int, float, str)):
        return {"kind": "static", "value": v}
    if isinstance(v, np.generic):
        return {"kind": "static", "value": v.item()}
    if isinstance(v, (tuple, list)) and all(x is None or isinstance(x, (bool, int, float, str)) for x in v):
        return {"kind": "static", "value": list(v), "seq": "tuple" if isinstance(v, tuple) else "list"}
    try:
        if isinstance(v, type) or isinstance(v, np.dtype):
            return {"kind": "dtype", "name": np.dtype(v).name}
    except TypeError:
        pass
    return {"kind": "opaque", "type": type(v).__name__}


def _mesh_size(v) -> int:
    """Devices of a data-parallel mesh argument (a registered name or a Mesh); 1 if none / unknown."""
    try:
        if isinstance(v, str):
            if not v:
                return 1
            from . import sharded_pool

            return int(sharded_pool.get(v)[0].shape[sharded_pool.AXIS])
        if hasattr(v, "shape") and hasattr(v, "axis_names"):
            return int(v.shape["data"]) if "data" in v.shape else int(v.size)
    except Exception:
        pass
    return 1


def _record(info: _Kernel, args, kwargs) -> None:
    jax = _jax()
    if info.sig is not None:
        bound = info.sig.bind(*args, **kwargs).arguments
    else:
        bound = {**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}
    spec, n_dev, traced = {}, 1, False
    for k, v in bound.items():
        if info.sig is not None and info.sig.parameters[k].kind in (inspect.Parameter.VAR_POSITIONAL,
                                                                    inspect.Parameter.VAR_KEYWORD):
            continue
        spec[k] = _spec(k, v)
        if k in ("mesh", "dp_mesh") and v:
            n_dev = max(n_dev, _mesh_size(v))
        traced = traced or isinstance(v, _tracer_type())
    key = json.dumps(spec, sort_keys=True)
    with _LOCK:
        recs = _SIGS.setdefault(info.name, {})
        r = recs.get(key)
        if r is None:
            recs[key] = {"name": info.name, "args": spec, "n_dev": n_dev, "count": 1, "traced": traced,
                         "order": len(recs)}
        else:
            r["count"] += 1
            r["traced"] = r["traced"] or traced


@functools.lru_cache(maxsize=None)
def _tracer_type():
    jax = _jax()
    t = getattr(jax.core, "Tracer", None)
    if t is None:
        from jax._src.core import Tracer as t
    return t


def signatures() -> List[dict]:
    with _LOCK:
        return [dict(r) for recs in _SIGS.values() for r in recs.values()]


def save_signatures(path: str | None = None) -> str:
    path = path or os.path.join(out_dir(), "kernel_signatures.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(signatures(), f, indent=1)
    return path


def reset_registry() -> None:
    with _LOCK:
        _SIGS.clear()


# ------------------------------------------------------------------------------------------------ kernel micro-benchmarks
def _fill(spec: dict, key, device, shard_axis: int | None, n_dev: int):
    """A concrete single-device array for an array spec (floats: normal; ints: 0; bool: True)."""
    jax, np = _jax(), _np()
    import jax.numpy as jnp

    shape = list(spec["shape"])
    if shard_axis is not None and n_dev > 1 and shard_axis < len(shape) and shape[shard_axis] % n_dev == 0:
        shape[shard_axis] //= n_dev
    dt = jnp.dtype(spec["dtype"])
    with jax.default_device(device):
        if jnp.issubdtype(dt, jnp.floating):
            x = jax.random.normal(key, shape, jnp.float32).astype(dt)
        elif dt == jnp.bool_:
            x = jnp.ones(shape, dt)
        else:
            x = jnp.zeros(shape, dt)
        return jax.device_put(x, device)


def _concretize(info: _Kernel, rec: dict, key, device, hooks: dict) -> Dict[str, Any]:
    jax = _jax()
    import jax.numpy as jnp

    shard = hooks.get("shard") or {}
    out, ks = {}, jax.random.split(key, len(rec["args"]) + 1)
    for i, (name, s) in enumerate(rec["args"].items()):
        if s["kind"] == "array":
            out[name] = _fill(s, ks[i], device, shard.get(name), rec.get("n_dev", 1))
        elif s["kind"] == "static":
            v = s["value"]
            out[name] = tuple(v) if s.get("seq") == "tuple" else v
        elif s["kind"] == "dtype":
            out[name] = getattr(jnp, s["name"], None) or jnp.dtype(s["name"])
        else:  # opaque (a mesh object, a callable): the parameter's default if it has one, else it can't be replayed
            p = info.sig.parameters.get(name) if info.sig else None
            if p is not None and p.default is not inspect.Parameter.empty:
                out[name] = p.default
            elif hooks.get("inputs"):
                out[name] = None  # the kernel's inputs hook builds it (e.g. a plan tuple)
            else:
                raise ValueError(f"argument {name!r} ({s.get('type')}) cannot be replayed")
    # a mesh-carrying call ran per device: replay without the mesh
    for m in ("mesh", "dp_mesh"):
        if m in out and not isinstance(out[m], (bool, int, float)):
            p = info.sig.parameters.get(m) if info.sig else None
            out[m] = p.default if p is not None and p.default is not inspect.Parameter.empty else ""
    if "interpret" in out:
        out["interpret"] = jax.default_backend() != "tpu"
    if hooks.get("inputs"):
        with jax.default_device(device):
            out = hooks["inputs"](out, ks[-1])
    return out


def _invoke(fn, sig, kwargs: dict):
    """Call fn with the leading parameters positionally and the rest by keyword."""
    kw, pos = dict(kwargs), []
    if sig is not None:
        for p in sig.parameters.values():
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and p.name in kw:
                pos.append(kw.pop(p.name))
            else:
                break
    return fn(*pos, **kw)


def _leaf_bytes(tree) -> int:
    jax = _jax()
    return sum(int(x.size) * x.dtype.itemsize for x in jax.tree_util.tree_leaves(tree) if hasattr(x, "dtype"))


def _cost(compiled) -> dict:
    try:
        ca = compiled.cost_analysis()
        if isinstance(ca, (list, tuple)):
            ca = ca[0] if ca else {}
        return {k: float(v) for k, v in (ca or {}).items() if isinstance(v, (int, float))}
    except Exception:
        return {}


def _time_fn(f, args, reps: int):
    """(median s, min s) over reps calls of a compiled f, each followed by block_until_ready."""
    jax = _jax()
    for _ in range(3):
        jax.block_until_ready(f(*args))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def _leaves_float(tree):
    jax = _jax()
    import jax.numpy as jnp

    return [x for x in jax.tree_util.tree_leaves(tree) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)]


def _bench_side(call: Callable, arrays: list, reps: int, grad_idx: list | None, cots: list | None):
    """Compile (separately) and time call(arrays) -> outputs; with grad_idx: value_and_grad of sum(out * cot) with
    respect to those array arguments. Returns (out, grads, timing dict)."""
    jax = _jax()
    import jax.numpy as jnp

    if grad_idx is None:
        f = jax.jit(lambda *a: call(list(a)))
        args = arrays
    else:
        n = len(arrays)

        def f_(*a):
            arrs, cs = list(a[:n]), a[n:]

            def loss(*fa):
                cur = list(arrs)
                for i, x in zip(grad_idx, fa):
                    cur[i] = x
                out = call(cur)
                return sum(jnp.sum(x.astype(jnp.float32) * c) for x, c in zip(_leaves_float(out), cs)), out

            (_, out), g = jax.value_and_grad(loss, argnums=tuple(range(len(grad_idx))), has_aux=True)(
                *[arrs[i] for i in grad_idx])
            return out, g

        f = jax.jit(f_)
        args = list(arrays) + list(cots)
    t0 = time.perf_counter()
    lowered = f.lower(*args)
    compiled = lowered.compile()
    compile_s = time.perf_counter() - t0
    res = compiled(*args)
    jax.block_until_ready(res)
    med, mn = _time_fn(compiled, args, reps)
    return res, {"median_s": med, "min_s": mn, "compile_s": compile_s, "cost": _cost(compiled)}


def benchmark_signature(info: _Kernel, rec: dict, reps: int = 20, grad: bool = True, seed: int = 0) -> dict:
    """Replay one recorded signature on ONE local device: kernel vs reference, forward (and forward + backward)."""
    jax, np = _jax(), _np()
    import jax.numpy as jnp

    hooks = info.hooks()
    device = jax.local_devices()[0]
    result: Dict[str, Any] = {"kernel": info.name, "count": rec.get("count", 0), "n_dev": rec.get("n_dev", 1),
                              "args": {k: (f"{v['dtype']}{v['shape']}" if v["kind"] == "array" else
                                           v.get("value", v.get("name", v.get("type"))))
                                       for k, v in rec["args"].items()},
                              "sig": sig_str(rec["args"]), "notes": []}
    pk = chip(device)
    peak_f = pk["tflops"] * 1e12 if pk else None
    peak_b = pk["hbm_gbps"] * 1e9 if pk else None
    try:
        concrete = _concretize(info, rec, jax.random.PRNGKey(seed), device, hooks)
    except Exception as e:
        result["error"] = f"inputs: {type(e).__name__}: {str(e)[:300]}"
        return result
    names = [k for k, v in concrete.items() if _is_array(v)]
    statics = {k: v for k, v in concrete.items() if k not in names}
    arrays = [concrete[k] for k in names]
    ref = hooks.get("reference")
    if isinstance(ref, str):
        ref = None

    def make_call(fn, sig):
        def call(arrs):
            return _invoke(fn, sig, {**statics, **dict(zip(names, arrs))})

        return call

    kcall = make_call(info.fn, info.sig)
    rcall = make_call(ref, inspect.signature(ref)) if ref is not None else None
    if rcall is not None:
        try:  # the reference's outputs in the kernel's dtypes (position by position): same cotangent alignment
            kleaves = jax.tree_util.tree_leaves(jax.eval_shape(lambda *a: kcall(list(a)), *arrays))
            raw = rcall

            def rcall(arrs, raw=raw, kleaves=kleaves):
                out = raw(arrs)
                leaves, tdef = jax.tree_util.tree_flatten(out)
                leaves = [x.astype(kl.dtype) if i < len(kleaves) and x.shape == kleaves[i].shape else x
                          for i, (x, kl) in enumerate(zip(leaves, kleaves + [None] * len(leaves)))]
                return jax.tree_util.tree_unflatten(tdef, leaves)
        except Exception as e:
            result["notes"].append(f"dtype alignment skipped: {e!r}"[:160])
    result["reference"] = getattr(ref, "__name__", None) if ref is not None else None
    if ref is None:
        result["notes"].append("no reference: time and bandwidth only")
    float_idx = [i for i, a in enumerate(arrays) if jnp.issubdtype(a.dtype, jnp.floating)]

    modes = [("fwd", None)]
    if grad and hooks.get("grad", True) and float_idx:
        modes.append(("fwd_bwd", float_idx))
    in_bytes = _leaf_bytes(arrays)
    for mode, gidx in modes:
        m: Dict[str, Any] = {}
        result[mode] = m
        try:
            cots = None
            if gidx is not None:
                shapes = jax.eval_shape(lambda *a: kcall(list(a)), *arrays)
                fl = [s for s in jax.tree_util.tree_leaves(shapes) if jnp.issubdtype(s.dtype, jnp.floating)]
                kk = jax.random.split(jax.random.PRNGKey(seed + 1), max(len(fl), 1))
                with jax.default_device(device):
                    cots = [jax.device_put(jax.random.normal(k, s.shape, jnp.float32), device)
                            for k, s in zip(kk, fl)]
                if rcall is not None:  # kernel and reference may return different numbers of leaves: use the common ones
                    rs = jax.eval_shape(lambda *a: rcall(list(a)), *arrays)
                    nf = len([s for s in jax.tree_util.tree_leaves(rs) if jnp.issubdtype(s.dtype, jnp.floating)])
                    cots = cots[:min(len(cots), nf)]
            kout, kt = _bench_side(kcall, arrays, reps, gidx, cots)
            m["kernel_ms"], m["kernel_min_ms"], m["kernel_compile_s"] = kt["median_s"] * 1e3, kt["min_s"] * 1e3, kt["compile_s"]
            out_bytes = _leaf_bytes(kout)
            io_bytes = in_bytes + out_bytes + (_leaf_bytes(cots) if cots else 0)
            m["io_bytes"] = io_bytes
            flops, src = None, None
            rout = rt = None
            if ref is not None:
                try:
                    rout, rt = _bench_side(rcall, arrays, reps, gidx, cots)
                except Exception as e:  # e.g. the dense reference of a fused kernel runs out of HBM: keep the kernel numbers
                    m["ref_error"] = f"reference failed: {type(e).__name__}: {str(e)[:160]}"
            if rt is not None:
                m["ref_ms"], m["ref_compile_s"] = rt["median_s"] * 1e3, rt["compile_s"]
                m["speedup"] = rt["median_s"] / kt["median_s"] if kt["median_s"] else None
                rf = rt["cost"].get("flops")
                m["ref_xla_flops"] = rf
                m["ref_xla_bytes"] = rt["cost"].get("bytes accessed")
                if rf:
                    flops, src = rf, "reference cost_analysis"
                cmp = hooks.get("compare")
                kk_out = kout[0] if gidx is not None else kout
                rr_out = rout[0] if gidx is not None else rout
                m["error"] = cmp(kk_out, rr_out) if cmp else _cmp_default(kk_out, rr_out)
                if gidx is not None:
                    m["grad_error"] = (_cmp_default(kout[1], rout[1]) if hooks.get("grad_error", True) else
                                       {"skipped": "the picks (top-k ids) can differ on near-ties: compare with the "
                                                   "kernel's unit test, which fixes them"})
            if hooks.get("flops") is not None:
                try:
                    f0 = float(hooks["flops"](concrete))
                    flops, src = (f0, "flops hook (useful FLOPs)") if mode == "fwd" else (3.0 * f0, "3 x the flops hook")
                except Exception as e:
                    result["notes"].append(f"flops hook failed: {e!r}"[:200])
            if flops is None and kt["cost"].get("flops"):
                flops, src = kt["cost"]["flops"], "kernel cost_analysis (CostEstimate)"
            m["flops"], m["flops_source"] = flops, src
            t = kt["median_s"]
            if flops:
                m["tflops"] = flops / t / 1e12
                if peak_f:
                    m["pct_peak_flops"] = 100 * flops / t / peak_f
            m["gbps"] = io_bytes / t / 1e9
            if peak_b:
                m["pct_peak_bw"] = 100 * io_bytes / t / peak_b
            if peak_f and peak_b:
                lb = max((flops or 0) / peak_f, io_bytes / peak_b)  # roofline lower bound of the time
                m["pct_roofline"] = 100 * lb / t if t else None
                m["bound"] = "compute" if (flops or 0) / peak_f >= io_bytes / peak_b else "memory"
        except Exception as e:
            m["error_text"] = f"{type(e).__name__}: {str(e)[:400]}"
    return result


_ABBR = {"float32": "f32", "bfloat16": "bf16", "float16": "f16", "int32": "i32", "int8": "i8", "bool": "b", "uint32": "u32"}


def sig_str(args: dict) -> str:
    """'q bf16[8,256,256] ... ; head_dim=64': the arrays, then the static arguments that are not trivial."""
    arrs, stat = [], []
    for k, v in args.items():
        if v["kind"] == "array":
            arrs.append(f"{k} {_ABBR.get(v['dtype'], v['dtype'])}[{','.join(map(str, v['shape']))}]")
        elif v["kind"] == "static" and k not in ("interpret", "dp_mesh", "mesh") and v["value"] not in ("", None):
            val = v["value"]
            stat.append(f"{k}={val:.4g}" if isinstance(val, float) else f"{k}={val}")
    return " ".join(arrs) + (" ; " + " ".join(stat) if stat else "")


def _cmp_default(a, b) -> dict:
    from . import kernel_refs

    return kernel_refs._compare_leaves(a, b)


def benchmark_kernels(only: str | None = None, reps: int | None = None, grad: bool = True, use_defaults: bool = False,
                      sigs: List[dict] | None = None, traced_only: bool = True, max_per_kernel: int = 4,
                      defaults_if_missing: bool = False, log=print) -> List[dict]:
    """Benchmark the registered kernels at their recorded signatures (or kernel_refs.DEFAULT_SIGS). Single device,
    local arrays only: safe to call on process 0 of a multihost job."""
    reps = reps or _env_int("MP_DEBUG_REPS", 20)
    from . import kernel_refs

    todo: List[tuple] = []
    recorded = sigs if sigs is not None else signatures()
    for name, info in sorted(_KERNELS.items()):
        if only and name != only:
            continue
        mine = sorted([r for r in recorded if r["name"] == name], key=lambda r: r.get("order", 0))
        if traced_only and any(r.get("traced") for r in mine):
            mine = [r for r in mine if r.get("traced")]
        if use_defaults or (not mine and defaults_if_missing):
            mine = [dict(r, name=name, count=0, n_dev=1) for r in kernel_refs.DEFAULT_SIGS.get(name, [])]
        # largest first (the most time), a few per kernel
        mine = sorted(mine, key=lambda r: -sum(_np().prod(s["shape"]) for s in r["args"].values()
                                              if s["kind"] == "array"))[:max_per_kernel]
        todo += [(info, r) for r in mine]
    out = []
    for info, rec in todo:
        t = time.perf_counter()
        try:
            r = benchmark_signature(info, rec, reps=reps, grad=grad)
        except Exception as e:
            r = {"kernel": info.name, "error": f"{type(e).__name__}: {str(e)[:300]}", "args": {}}
        r["wall_s"] = time.perf_counter() - t
        out.append(r)
        log(f"  kernel {info.name}: " + _kernel_line(r))
    return out


def _kernel_line(r: dict) -> str:
    if "error" in r and "fwd" not in r:
        return f"ERROR {r['error']}"
    f = r.get("fwd", {})
    if "error_text" in f:
        return f"ERROR {f['error_text'][:160]}"
    err = f.get("error") or {}
    return (f"fwd {f.get('kernel_ms', float('nan')):.3f} ms"
            + (f" vs ref {f['ref_ms']:.3f} ms (x{f['speedup']:.2f})" if f.get("ref_ms") else "")
            + (f", rel err {err['rel']:.2e}" if "rel" in err else ""))


# ------------------------------------------------------------------------------------------------ compile watch
class _CompileWatch:
    """Counts compilations and what triggered them: jax.monitoring durations, the 'Compiling f with global shapes
    and types [...]' log lines (jax_log_compiles) and 'TRACING CACHE MISS' explanations (jax_explain_cache_misses)."""

    def __init__(self):
        self.events: List[dict] = []
        self.logs: List[dict] = []
        self.step = -1
        self.paused = 0
        self._handler = None
        self._listener = False

    def install(self) -> None:
        jax = _jax()
        for flag in ("jax_log_compiles", "jax_explain_cache_misses"):
            try:
                jax.config.update(flag, True)
            except Exception:
                pass
        watch = self

        class H(logging.Handler):
            def emit(self, record):
                if watch.paused:
                    return
                try:
                    msg = record.getMessage()
                except Exception:
                    return
                if msg.startswith("Compiling ") or "CACHE MISS" in msg or "cache miss" in msg:
                    watch.logs.append({"t": time.time(), "step": watch.step, "msg": msg[:1500]})

        self._handler = H(level=logging.DEBUG)
        lg = logging.getLogger("jax")
        lg.addHandler(self._handler)
        if lg.level == logging.NOTSET or lg.level > logging.WARNING:
            lg.setLevel(logging.WARNING)
        try:
            import jax.monitoring as mon

            def listener(event, duration, **kw):
                if not watch.paused and "compile" in event:
                    watch.events.append({"t": time.time(), "step": watch.step, "event": event, "s": float(duration)})

            mon.register_event_duration_secs_listener(listener)
            self._listener = True
        except Exception:
            pass

    def summary(self, window_start_step: int) -> dict:
        be = [e for e in self.events if "backend_compile" in e["event"]]
        comp_logs = [l for l in self.logs if l["msg"].startswith("Compiling ")]
        # misses of the first step are every function being traced once; later ones are the interesting ones
        miss_logs = [l for l in self.logs if ("CACHE MISS" in l["msg"] or "cache miss" in l["msg"]) and l["step"] >= 1]
        after = [e for e in be if e["step"] > window_start_step - 1 and e["step"] >= 1]  # steps after the first
        return {"backend_compiles": len(be), "backend_compile_s": sum(e["s"] for e in be),
                "largest_compile_s": max([e["s"] for e in be], default=None),  # the train step, in practice
                "recompiles_after_first_step": len([e for e in be if e["step"] >= 1]),
                "compile_events": be[:60], "compiling_logs": comp_logs[:60], "cache_miss_logs": miss_logs[:60],
                "after_warmup": len(after)}


_WATCH = _CompileWatch()


# ------------------------------------------------------------------------------------------------ HLO parsing
_INSTR = re.compile(r"^\s*(?:ROOT\s+)?%?([\w.\-]+)\s*=\s*(.+)$", re.S)  # S: a trace names ops by multi-line text
_OPNAME = re.compile(r'op_name="([^"]*)"')
_CALLS = re.compile(r"(?:calls|to_apply|body)=%?([\w.\-]+)")
_TARGET = re.compile(r'custom_call_target="([^"]*)"')


def _parse_instr(line: str):
    """(instruction name, info) of one HLO instruction line (also the text a TPU trace uses as an op's name), else None."""
    m = _INSTR.match(line)
    if not m:
        return None
    name, rest = m.group(1), m.group(2)
    # the opcode is the first identifier followed by "(" after the result shape
    opm = re.match(r"\s*([a-z][a-z0-9\-_.]*)\(", rest[_after_shape(rest):])
    on = _OPNAME.search(rest)
    cm = _CALLS.search(rest)
    tg = _TARGET.search(rest)
    return name, {"opcode": opm.group(1) if opm else "", "op_name": on.group(1) if on else "",
                  "calls": cm.group(1) if cm else "", "target": tg.group(1) if tg else ""}


def parse_hlo(text: str) -> Dict[str, dict]:
    """instruction name -> {opcode, op_name, calls, target, inner (op_names), inner_opcodes} of an optimized HLO module
    (the inner ones: of the computation a fusion / while calls, a few levels deep)."""
    info: Dict[str, dict] = {}
    comp_ops: Dict[str, List[str]] = collections.defaultdict(list)
    comp_opc: Dict[str, set] = collections.defaultdict(set)
    comp_calls: Dict[str, set] = collections.defaultdict(set)
    cur = None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("HloModule"):
            continue
        if s.endswith("{") and "=" not in s.split("(")[0]:
            cur = s.split()[0].lstrip("%") if not s.startswith("ENTRY") else s.split()[1].lstrip("%")
            cur = cur.split("(")[0]
            continue
        if s == "}":
            cur = None
            continue
        r = _parse_instr(line)
        if r is None:
            continue
        name, v = r
        v["comp"] = cur
        info[name] = v
        if cur:
            if v["op_name"]:
                comp_ops[cur].append(v["op_name"])
            comp_opc[cur].add(v["opcode"])
            if v["calls"]:
                comp_calls[cur].add(v["calls"])

    def closure(c, depth=0):
        ops, opc = list(comp_ops.get(c, [])), set(comp_opc.get(c, ()))
        if depth < 3:
            for sub in comp_calls.get(c, ()):
                o2, c2 = closure(sub, depth + 1)
                ops += o2
                opc |= c2
        return ops, opc

    for v in info.values():
        if v["calls"]:
            ops, opc = closure(v["calls"])
            v["inner"], v["inner_opcodes"] = ops[:60], sorted(opc)
        else:
            v["inner"], v["inner_opcodes"] = [], []
    return info


def _after_shape(rest: str) -> int:
    """Index in `rest` where the result shape ends (shapes may be tuples with nested parentheses)."""
    i, depth = 0, 0
    while i < len(rest):
        c = rest[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == " " and depth == 0 and i > 0:
            return i
        i += 1
    return 0


# ------------------------------------------------------------------------------------------------ trace loading
class Ev:
    __slots__ = ("plane", "line", "name", "ts", "dur", "stats")

    def __init__(self, plane, line, name, ts, dur, stats):
        self.plane, self.line, self.name, self.ts, self.dur, self.stats = plane, line, name, ts, dur, stats


def _find_trace_files(path: str) -> tuple:
    xp = sorted(glob.glob(os.path.join(path, "**", "*.xplane.pb"), recursive=True))
    js = sorted(glob.glob(os.path.join(path, "**", "*.trace.json.gz"), recursive=True)
                + glob.glob(os.path.join(path, "**", "perfetto_trace.json.gz"), recursive=True))
    return xp, js


def _stat_val(v):
    if isinstance(v, (bytes, bytearray)):
        try:
            return v.decode("utf-8", "replace")
        except Exception:
            return str(v)
    return v


def load_events(path: str, plane_re: str = r"/device:TPU:0\b") -> tuple:
    """Events (ns timestamps) of the first TPU device plane of a trace directory: (events, source, notes).
    Reads the .xplane.pb through jax.profiler.ProfileData when this JAX has it, else a .trace.json.gz."""
    xp, js = _find_trace_files(path)
    notes: List[str] = []
    if xp:
        try:
            from jax.profiler import ProfileData  # type: ignore

            data = ProfileData.from_file(xp[-1]) if hasattr(ProfileData, "from_file") else ProfileData.from_serialized_xspace(open(xp[-1], "rb").read())
            evs: List[Ev] = []
            planes = list(data.planes)
            sel = [p for p in planes if re.search(plane_re, p.name)]
            if not sel:  # not a TPU trace (CPU / GPU test): take the busiest device-like plane
                sel = [p for p in planes if "device" in p.name.lower() or "gpu" in p.name.lower()][:1]
                notes.append(f"no plane matching {plane_re}; planes: {[p.name for p in planes][:12]}")
            for p in sel[:1]:
                for ln in p.lines:
                    for e in ln.events:
                        try:
                            st = {k: _stat_val(v) for k, v in e.stats}
                        except Exception:
                            st = {}
                        evs.append(Ev(p.name, ln.name, e.name, float(e.start_ns), float(e.duration_ns), st))
            if evs:
                return evs, "xplane.pb via jax.profiler.ProfileData: " + os.path.basename(xp[-1]), notes
            notes.append("the xplane.pb has no events on a TPU plane")
        except ImportError:
            notes.append("jax.profiler.ProfileData is not available in this JAX")
        except Exception as e:
            notes.append(f"ProfileData failed: {type(e).__name__}: {str(e)[:200]}")
    if js:
        try:
            d = json.load(gzip.open(js[-1]))
            ev = d["traceEvents"]
            pids = {e["pid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"}
            tids = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev
                    if e.get("ph") == "M" and e.get("name") == "thread_name"}
            tpu = [p for p, n in pids.items() if re.search(plane_re, n)] or []
            evs = [Ev(pids[e["pid"]], tids.get((e["pid"], e["tid"]), str(e["tid"])), e["name"], e["ts"] * 1e3,
                      e["dur"] * 1e3, e.get("args", {})) for e in ev if e.get("ph") == "X" and e["pid"] in tpu]
            if evs:
                return evs, "trace.json.gz: " + os.path.basename(js[-1]), notes
            notes.append("the trace.json.gz has no events on a TPU plane")
        except Exception as e:
            notes.append(f"trace.json.gz failed: {type(e).__name__}: {str(e)[:200]}")
    notes.append("no parseable trace: open the .xplane.pb with TensorBoard (tensorboard --logdir <dir>, Profile tab), "
                 "xprof, or `python -m memory_pool_model.perfdebug summarize` on a JAX with jax.profiler.ProfileData")
    return [], "none", notes


# ------------------------------------------------------------------------------------------------ trace summary
SCOPES = ("embed", "attention", "ffn", "slab", "router", "pool", "ce", "optimizer")
_COLL = ("all-reduce", "all-gather", "reduce-scatter", "all-to-all", "collective-permute", "collective-broadcast",
         "ragged-all-to-all")
_CONTAINER = re.compile(r"^(while|conditional|call)([.\-_]\d+)?$")


def _base(name: str) -> str:
    return re.sub(r"(\.\d+)+$", "", name)


def _collective_kind(name: str, opcode: str, cat: str) -> Optional[str]:
    for s in (opcode, name, cat):
        s = (s or "").lower()
        for c in _COLL:
            if c in s:
                return c
    return None


_GENERIC = ("pallas_call", "custom-call", "shard_map", "fusion", "call", "jit", "pjit", "while")


def _strip_wrappers(c: str) -> str:
    """'transpose(jvp(ce))' -> 'ce'."""
    while True:
        m = re.fullmatch(r"(?:transpose|jvp|vmap|checkpoint|remat|rematted_computation|jit|pjit)\((.*)\)", c)
        if not m:
            return c
        c = m.group(1)


def _pallas_name(name: str, h: dict, stats: dict) -> Optional[str]:
    """Display name of a Pallas / Mosaic custom call, or None if this op is not one. Kernels given a name= show up as
    the HLO instruction's name (splash_mha_fwd_residuals, d4_window_fwd); others are named after the scope they sit in
    ("ce (bwd)", "slab_table_1._read (fwd)")."""
    h = h or {}
    tgt = h.get("target", "")
    on = h.get("op_name") or str(stats.get("tf_op", ""))
    if not ("tpu_custom_call" in tgt or "mosaic" in tgt.lower() or "pallas_call" in on
            or (not h and _base(name).startswith("custom-call"))):
        return None
    base = _base(name)
    if base and not base.startswith(_GENERIC) and base != "pallas_call":
        return base
    m = re.search(r"pallas_call\[(?:[^\]]*?)name=([\w\-]+)", on)
    if m:
        return m.group(1)
    comps = [c for c in on.split("/") if c]
    bwd = any(c.startswith("transpose(") for c in comps)
    clean = [_strip_wrappers(c) for c in comps]
    clean = [c for c in clean if c and c not in _GENERIC and not c.startswith(("jit(", "pjit("))]
    label = "/".join(clean[-2:]) if clean else base or name
    return f"{label} ({'bwd' if bwd else 'fwd'})"


def _scope_of(op_names: List[str]) -> tuple:
    """(innermost known scope, is_backward) from op_name paths (the op's own, then those inside a fusion)."""
    bwd = False
    for on in op_names:
        if not on:
            continue
        comps = on.split("/")
        found = [c for c in comps if c in SCOPES]
        if found:
            return found[-1], any("transpose(" in c for c in comps)
        bwd = bwd or any("transpose(" in c for c in comps)
    return None, bwd


def _union(intervals: List[tuple]) -> List[tuple]:
    out: List[list] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _overlap(span: tuple, merged: List[tuple]) -> float:
    a, b = span
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in merged if y > a and x < b)


def summarize_events(events: List[Ev], hlo: Dict[str, dict] | None = None, top: int = 25) -> dict:
    """Device-time summary of one TPU's trace: see the module docstring (section 3). Times in ms."""
    hlo = hlo or {}
    out: Dict[str, Any] = {"ok": False}
    lines = collections.Counter(e.line for e in events)
    out["lines"] = dict(lines.most_common(12))
    mods = [e for e in events if "XLA Modules" in e.line]
    ops = [e for e in events if e.line == "XLA Ops" or "XLA Ops" in e.line]
    if not ops:
        out["error"] = "no 'XLA Ops' line in the trace (lines: %s)" % list(lines)[:10]
        return out
    # step modules: the module name with the most total time (the train step)
    groups: Dict[str, List[Ev]] = collections.defaultdict(list)
    for m in mods:
        groups[_base(re.sub(r"\(\d+\)$", "", m.name))].append(m)
    out["modules"] = [{"name": k, "count": len(v), "total_ms": sum(e.dur for e in v) / 1e6}
                      for k, v in sorted(groups.items(), key=lambda kv: -sum(e.dur for e in kv[1]))[:8]]
    if groups:
        step_name, steps = max(groups.items(), key=lambda kv: sum(e.dur for e in kv[1]))
        steps = sorted(steps, key=lambda e: e.ts)
        spans = [(e.ts, e.ts + e.dur) for e in steps]
        in_step = [o for o in ops if any(a <= o.ts and o.ts + o.dur <= b + 1 for a, b in spans)]
    else:  # no module line: all ops, one "step"
        step_name = "(no XLA Modules line)"
        t0, t1 = min(o.ts for o in ops), max(o.ts + o.dur for o in ops)
        spans, steps, in_step = [(t0, t1)], [Ev("", "", step_name, t0, t1 - t0, {})], ops
    n_steps = len(spans)
    step_ms = sum(b - a for a, b in spans) / n_steps / 1e6
    out.update(step_module=step_name, n_steps=n_steps, device_step_ms=step_ms)
    if len(spans) > 1:
        gaps = [(spans[i + 1][0] - spans[i][1]) / 1e6 for i in range(len(spans) - 1)]
        out["gap_between_steps_ms"] = sum(gaps) / len(gaps)

    # drop containers (an event that contains the next op: while / call bodies)
    in_step.sort(key=lambda e: (e.ts, -e.dur))
    leaf = []
    for i, e in enumerate(in_step):
        nxt = in_step[i + 1] if i + 1 < len(in_step) else None
        if _CONTAINER.match(_base(e.name)) or (nxt is not None and nxt.ts < e.ts + e.dur and nxt.ts + nxt.dur <= e.ts + e.dur + 1
                                                and nxt.dur < e.dur):
            continue
        leaf.append(e)

    cat_time: Dict[str, float] = collections.defaultdict(float)
    cat_count: Dict[str, int] = collections.Counter()
    by_op: Dict[str, dict] = {}
    scope_time: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: {"fwd": 0.0, "bwd": 0.0})
    pallas: Dict[str, dict] = {}
    coll: Dict[str, dict] = collections.defaultdict(lambda: {"ms": 0.0, "n": 0, "inflight_ms": 0.0, "overlapped_ms": 0.0})
    compute_iv: List[tuple] = []
    all_iv: List[tuple] = []
    starts: Dict[tuple, Ev] = {}
    coll_ops: List[tuple] = []
    for e in leaf:
        own = _parse_instr(e.name)  # a TPU xplane names an op by its HLO text: "%fusion.3 = bf16[..] fusion(..), ..."
        nm = own[0] if own else e.name.lstrip("%")
        h = hlo.get(nm) or hlo.get(_base(nm)) or (own[1] if own else {})
        e.name = nm
        st = e.stats
        opcode = h.get("opcode", "")
        hcat = str(st.get("hlo_category", "")).lower()
        op_names = [h.get("op_name", ""), str(st.get("tf_op", ""))] + list(h.get("inner", []))
        scope, bwd = _scope_of(op_names)
        pk = _pallas_name(e.name, h, st)
        ck = _collective_kind(e.name, opcode, hcat) or next(
            (c for o in h.get("inner_opcodes", ()) for c in _COLL if c in o), None)
        low = (opcode or e.name).lower()
        if pk:
            cat = "pallas"
            pallas.setdefault(pk, {"ms": 0.0, "n": 0})
            pallas[pk]["ms"] += e.dur / 1e6
            pallas[pk]["n"] += 1
        elif ck:
            cat = "collective:" + ck
        elif (any(s in hcat for s in ("convolution", "matmul", "dot")) or opcode in ("dot", "convolution")
              or {"dot", "convolution"} & set(h.get("inner_opcodes", ()))
              or any(("dot_general" in on or "conv_general" in on) for on in h.get("inner", [])) or "dot_general" in op_names[0]):
            cat = "matmul"
        elif opcode in ("copy", "transpose", "copy-start", "copy-done") or "data formatting" in hcat or "copy" in low.split(".")[0] or low.startswith("transpose"):
            cat = "copy/layout"
        elif opcode in ("infeed", "outfeed", "send", "recv", "send-done", "recv-done") or "host" in hcat:
            cat = "host transfer"
        else:
            cat = "other fusion/elementwise"
        ms = e.dur / 1e6
        all_iv.append((e.ts, e.ts + e.dur))
        cat_time[cat] += ms
        cat_count[cat] += 1
        if not cat.startswith("collective") and not low.endswith(("-start", "-done")):
            compute_iv.append((e.ts, e.ts + e.dur))
        key = e.name
        o = by_op.setdefault(key, {"name": key, "ms": 0.0, "n": 0, "cat": cat, "scope": scope or "-",
                                   "long": str(st.get("long_name", ""))[:160] or (h.get("op_name", "") or "")[-120:],
                                   "pallas": pk})
        o["ms"] += ms
        o["n"] += 1
        scope_time[scope or "(no scope)"]["bwd" if bwd else "fwd"] += ms
        if ck:
            coll[ck]["ms"] += ms
            coll[ck]["n"] += 1
            coll_ops.append((ck, e))
    # async collectives: in-flight span, and its overlap with compute. A TPU xplane has an "Async XLA Ops" line (one
    # event from the -start to the -done); else the spans are paired from the -start / -done ops of the ops line
    merged = _union(compute_iv)
    async_evs = [e for e in events if e.line.startswith("Async XLA Ops") and any(a <= e.ts <= b for a, b in spans)]
    for e in async_evs:
        own = _parse_instr(e.name)
        h = hlo.get(own[0]) if own else None
        info_ = (h or (own[1] if own else {}))
        ck = _collective_kind(own[0] if own else e.name, info_.get("opcode", ""), "") or next(
            (c for o in info_.get("inner_opcodes", ()) for c in _COLL if c in o), None)
        if ck:
            coll[ck]["inflight_ms"] += e.dur / 1e6
            coll[ck]["overlapped_ms"] += _overlap((e.ts, e.ts + e.dur), merged) / 1e6
    for ck, e in ([] if async_evs else coll_ops):
        base = re.sub(r"-(start|done)(\.\d+)?$", "", e.name)
        ident = re.search(r"\.(\d+)$", e.name)
        if re.search(r"-start(\.\d+)?$", e.name):
            starts[(base, ident.group(1) if ident else "")] = e
        elif re.search(r"-done(\.\d+)?$", e.name):
            s = starts.pop((base, ident.group(1) if ident else ""), None)
            if s is not None:
                span = (s.ts, e.ts + e.dur)
                coll[ck]["inflight_ms"] += (span[1] - span[0]) / 1e6
                coll[ck]["overlapped_ms"] += _overlap(span, merged) / 1e6
    busy = sum(b - a for a, b in _union(all_iv)) / 1e6 / n_steps
    total_leaf = sum(cat_time.values()) / n_steps
    out["ok"] = True
    out["busy_ms"] = busy
    out["idle_in_step_ms"] = max(0.0, step_ms - busy)
    out["categories"] = [{"category": k, "ms_per_step": v / n_steps, "pct": 100 * v / n_steps / step_ms if step_ms else 0,
                          "n_per_step": cat_count[k] / n_steps}
                         for k, v in sorted(cat_time.items(), key=lambda kv: -kv[1])]
    out["categories"].append({"category": "idle gaps in step", "ms_per_step": out["idle_in_step_ms"],
                              "pct": 100 * out["idle_in_step_ms"] / step_ms if step_ms else 0, "n_per_step": 0})
    out["leaf_sum_ms_per_step"] = total_leaf
    out["pallas"] = [{"kernel": k, "ms_per_step": v["ms"] / n_steps, "pct": 100 * v["ms"] / n_steps / step_ms if step_ms else 0,
                      "calls_per_step": v["n"] / n_steps} for k, v in sorted(pallas.items(), key=lambda kv: -kv[1]["ms"])]
    out["collectives"] = [{"kind": k, "ms_per_step": v["ms"] / n_steps, "pct": 100 * v["ms"] / n_steps / step_ms if step_ms else 0,
                           "calls_per_step": v["n"] / n_steps, "inflight_ms_per_step": v["inflight_ms"] / n_steps,
                           "overlap_pct": (100 * v["overlapped_ms"] / v["inflight_ms"]) if v["inflight_ms"] else None}
                          for k, v in sorted(coll.items(), key=lambda kv: -kv[1]["ms"])]
    ranked = sorted(by_op.values(), key=lambda o: -o["ms"])
    out["top_ops"] = [{**o, "ms_per_step": o["ms"] / n_steps, "pct": 100 * o["ms"] / n_steps / step_ms if step_ms else 0}
                      for o in ranked[:top]]
    out["scopes"] = [{"scope": k, "fwd_ms": v["fwd"] / n_steps, "bwd_ms": v["bwd"] / n_steps,
                      "pct": 100 * (v["fwd"] + v["bwd"]) / n_steps / step_ms if step_ms else 0}
                     for k, v in sorted(scope_time.items(), key=lambda kv: -(kv[1]["fwd"] + kv[1]["bwd"]))]
    out["hlo_joined"] = bool(hlo)
    return out


def summarize_trace(path: str, hlo_text: str | None = None, top: int = 25) -> dict:
    """Load a trace directory and summarize it (works offline; no device needed)."""
    events, source, notes = load_events(path)
    hlo = parse_hlo(hlo_text) if hlo_text else None
    if hlo is None:
        cand = [os.path.join(path, "..", "hlo_optimized.txt"), os.path.join(path, "hlo_optimized.txt")]
        for c in cand:
            if os.path.exists(c):
                hlo = parse_hlo(open(c).read())
                break
    if not events:
        return {"ok": False, "error": "no events", "source": source, "notes": notes}
    r = summarize_events(events, hlo, top)
    r["source"], r["notes"] = source, notes
    return r


# ------------------------------------------------------------------------------------------------ compiled step
def analyze_compiled(jitted, args: tuple, kwargs: dict) -> tuple:
    """AOT lower + compile of a jitted function with the arguments of a real call (never run: it may donate).
    Returns (info dict, optimized HLO text)."""
    t0 = time.perf_counter()
    lowered = jitted.lower(*args, **kwargs)
    t1 = time.perf_counter()
    compiled = lowered.compile()
    t2 = time.perf_counter()
    info: Dict[str, Any] = {"lower_s": t1 - t0, "compile_s": t2 - t1}
    ca = _cost(compiled)
    info["cost"] = {k: ca[k] for k in sorted(ca) if not k.startswith("bytes accessed") or k == "bytes accessed"}
    info["flops"] = ca.get("flops")
    info["bytes_accessed"] = ca.get("bytes accessed")
    info["transcendentals"] = ca.get("transcendentals")
    info["cost_all_keys"] = len(ca)
    try:
        ma = compiled.memory_analysis()
        info["memory"] = {a: int(getattr(ma, a)) for a in dir(ma) if a.endswith("size_in_bytes") and not a.startswith("_")}
    except Exception as e:
        info["memory"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    try:
        text = compiled.as_text()
    except Exception:
        text = ""
    info["hlo_stats"] = hlo_stats(text)
    return info, text


def hlo_stats(text: str) -> dict:
    ops = collections.Counter()
    pallas = 0
    for line in text.splitlines():
        m = _INSTR.match(line)
        if not m:
            continue
        rest = m.group(2)
        mo = re.match(r"\s*([a-z][a-z0-9\-_.]*)\(", rest[_after_shape(rest):])
        if mo:
            ops[mo.group(1)] += 1
        if "tpu_custom_call" in rest:
            pallas += 1
    return {"instructions": sum(ops.values()), "fusions": ops.get("fusion", 0), "while": ops.get("while", 0),
            "pallas_custom_calls": pallas, "custom_calls": ops.get("custom-call", 0),
            "collectives": {k: v for k, v in ops.items() if any(c in k for c in _COLL)}}


def memory_report() -> List[dict]:
    jax = _jax()
    rows = []
    for d in jax.local_devices():
        try:
            s = d.memory_stats() or {}
        except Exception:
            s = {}
        rows.append({"device": str(d), "peak_gb": s.get("peak_bytes_in_use", 0) / 1e9,
                     "in_use_gb": s.get("bytes_in_use", 0) / 1e9, "limit_gb": s.get("bytes_limit", 0) / 1e9,
                     "largest_alloc_gb": s.get("largest_alloc_size", 0) / 1e9})
    return rows


def _barrier(tag: str, timeout_s: float = 4 * 3600.0) -> None:
    """Host-level barrier across processes (no device collective, so a long wait cannot hit a collective timeout)."""
    jax = _jax()
    if jax.process_count() == 1:
        return
    try:
        from jax._src import distributed

        client = distributed.global_state.client
        client.wait_at_barrier(tag, int(timeout_s * 1000))
        return
    except Exception as e:
        print(f"perfdebug: host barrier unavailable ({type(e).__name__}); using a device barrier", flush=True)
    from . import multihost

    multihost.agree(0)


# ------------------------------------------------------------------------------------------------ session (train.py hooks)
def adjust_config(tcfg):
    """Debug runs: no eval, checkpoints or samples (they would land in the window or write to the live run's paths)."""
    import dataclasses

    return dataclasses.replace(tcfg, eval_every=10**9, checkpoint_every=0, sample_every=0)


class Session:
    """The hooks train.run calls (all of them are no-ops until the window): before_step / after_step."""

    def __init__(self, tcfg, mcfg, start: int, fpt: float, peak: float | None, n_dev: int):
        jax = _jax()
        self.tcfg, self.mcfg, self.start = tcfg, mcfg, start
        self.warmup = max(1, _env_int("MP_DEBUG_WARMUP", 20))
        self.window = max(1, _env_int("MP_DEBUG_STEPS", 10))
        self.exit = True  # always: a debug run has no checkpoints, so it must not keep training
        self.dir = out_dir()
        self.fpt, self.peak, self.n_dev = fpt, peak, n_dev
        self.main = jax.process_index() == 0
        self.first_window = start + self.warmup
        self.last_window = self.first_window + self.window - 1
        if tcfg.steps < self.last_window:
            raise ValueError(f"MP_DEBUG: --steps {tcfg.steps} ends before the measured window (steps "
                             f"{self.first_window}..{self.last_window} = MP_DEBUG_WARMUP {self.warmup} + MP_DEBUG_STEPS "
                             f"{self.window}); use --steps >= {self.last_window}")
        os.makedirs(self.dir, exist_ok=True)
        self.rows: List[dict] = []
        self.first_dispatch_s = None
        self.analysis: dict | None = None
        self.hlo_text = ""
        self.trace_dir = os.path.join(self.dir, "trace")
        self.tracing = False
        self.finished = False
        self.tokens_per_step = 0
        self._t_dispatch = 0.0
        self.sections_errors: Dict[str, str] = {}
        _WATCH.install()
        if self.main:
            print(f"perfdebug: ON. {self.warmup} warm-up steps, then steps {self.first_window}..{self.last_window} "
                  f"are measured and traced; report -> {self.dir}/report.md"
                  + (" (the run stops after the report)" if self.exit else ""), flush=True)

    @staticmethod
    def create(tcfg, mcfg, start, fpt, peak, n_dev) -> "Session":
        return Session(tcfg, mcfg, start, fpt, peak, n_dev)

    # -- hooks ----------------------------------------------------------------------------
    def before_step(self, step: int, trainer, state, batch, rng, kw: dict, data_s: float, tokens: int) -> None:
        jax = _jax()
        _WATCH.step = step - self.start
        self.tokens_per_step = tokens
        self._data_s = data_s
        if step == self.first_window:
            jax.block_until_ready(state)  # drain: the trace starts on an idle device
            self._analyze_step(trainer, state, batch, rng, kw)
            if self.main:
                try:
                    os.makedirs(self.trace_dir, exist_ok=True)
                    jax.profiler.start_trace(self.trace_dir)
                    self.tracing = True
                except Exception as e:
                    self.sections_errors["trace"] = f"start_trace: {type(e).__name__}: {str(e)[:300]}"
            self._t_window0 = time.perf_counter()
        self._t_dispatch = time.perf_counter()

    def after_step(self, step: int, state, metrics) -> None:
        jax = _jax()
        t_ret = time.perf_counter()
        if step == self.start:
            self.first_dispatch_s = t_ret - self._t_dispatch  # trace + compile + first dispatch
        if self.first_window <= step <= self.last_window:
            jax.block_until_ready((state, metrics))
            t_done = time.perf_counter()
            self.rows.append({"step": step, "data_s": self._data_s, "dispatch_s": t_ret - self._t_dispatch,
                              "device_s": t_done - self._t_dispatch})
        if step == self.last_window:
            self.finish()

    # -- analysis -------------------------------------------------------------------------
    def _analyze_step(self, trainer, state, batch, rng, kw: dict) -> None:
        """AOT-compile the train step with this step's exact arguments (a second compile, outside the window)."""
        _WATCH.paused += 1
        try:
            self.analysis, self.hlo_text = analyze_compiled(trainer._jit_step, (state, batch, rng), kw)
            self.analysis["static_kwargs"] = {k: (v if isinstance(v, (bool, int, float, str, type(None))) else str(v))
                                              for k, v in kw.items()}
        except Exception as e:
            self.sections_errors["compiled_step"] = f"{type(e).__name__}: {str(e)[:500]}"
        finally:
            _WATCH.paused -= 1

    def finish(self) -> None:
        jax = _jax()
        if self.tracing:
            try:
                jax.profiler.stop_trace()
            except Exception as e:
                self.sections_errors["trace"] = f"stop_trace: {type(e).__name__}: {str(e)[:300]}"
            self.tracing = False
        _WATCH.paused += 1  # the analysis below compiles a lot: not recompiles of the run
        t0 = time.perf_counter()
        try:
            mem = memory_report()
            if self.main:
                try:
                    jax.profiler.save_device_memory_profile(os.path.join(self.dir, "memory.prof"))
                except Exception as e:
                    self.sections_errors["memory_profile"] = f"{type(e).__name__}: {str(e)[:200]}"
                self._report(mem)
            else:
                with open(os.path.join(self.dir, f"memory_process{jax.process_index()}.json"), "w") as f:
                    json.dump(mem, f)
        except Exception as e:  # the report must never kill the run
            print(f"perfdebug: report failed: {type(e).__name__}: {e}", flush=True)
        finally:
            _WATCH.paused -= 1
        _barrier("mp_debug_report_done")
        self.finished = True
        if self.main:
            print(f"perfdebug: report written in {time.perf_counter() - t0:.0f} s: {self.dir}/report.md", flush=True)

    # -- report ---------------------------------------------------------------------------
    def _report(self, mem: List[dict]) -> None:
        jax = _jax()
        R: Dict[str, Any] = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "jax": jax.__version__,
                             "device_kind": jax.devices()[0].device_kind, "devices": jax.device_count(),
                             "local_devices": jax.local_device_count(), "processes": jax.process_count(),
                             "platform": jax.default_backend(), "options": {
                                 "warmup": self.warmup, "window": self.window, "exit": self.exit}}
        R["config"] = {"model": self._dc(self.mcfg), "train": self._dc(self.tcfg)}
        pk = chip()
        R["chip"] = pk
        R["step"] = self._timing(pk)
        if self.hlo_text:
            with open(os.path.join(self.dir, "hlo_optimized.txt"), "w") as f:
                f.write(self.hlo_text)
        R["compiled"] = self._compiled_section(pk, R["step"])
        # trace
        try:
            R["trace"] = summarize_trace(self.trace_dir, self.hlo_text) if os.path.isdir(self.trace_dir) else {
                "ok": False, "error": "no trace directory"}
        except Exception as e:
            R["trace"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        R["recompiles"] = _WATCH.summary(self.first_window - self.start)
        R["memory"] = mem
        save_signatures(os.path.join(self.dir, "kernel_signatures.json"))
        try:
            R["kernels"] = benchmark_kernels(log=lambda s: print("perfdebug:" + s, flush=True))
        except Exception as e:
            R["kernels"] = []
            self.sections_errors["kernels"] = f"{type(e).__name__}: {str(e)[:300]}"
        R["errors"] = self.sections_errors
        R["hints"] = make_hints(R)
        with open(os.path.join(self.dir, "report.json"), "w") as f:
            json.dump(R, f, indent=1, default=str)
        with open(os.path.join(self.dir, "report.md"), "w") as f:
            f.write(render_markdown(R))

    @staticmethod
    def _dc(cfg) -> dict:
        import dataclasses

        return {k: (v if isinstance(v, (bool, int, float, str, type(None))) else str(v))
                for k, v in dataclasses.asdict(cfg).items()}

    def _timing(self, pk: dict | None) -> dict:
        rows = self.rows
        if not rows:
            return {"error": "no window steps ran"}
        n = len(rows)
        mean = lambda k: sum(r[k] for r in rows) / n
        tok = self.tokens_per_step
        dev = mean("device_s")
        total = mean("device_s") + mean("data_s")
        out = {"n": n, "tokens_per_step": tok, "data_wait_s": mean("data_s"), "dispatch_s": mean("dispatch_s"),
               "device_s": dev, "device_s_min": min(r["device_s"] for r in rows),
               "device_s_max": max(r["device_s"] for r in rows), "step_total_s": total,
               "first_step_dispatch_s": self.first_dispatch_s, "tokens_per_s_device": tok / dev,
               "tokens_per_s_with_data": tok / total, "rows": rows}
        if self.peak:
            out["mfu_model"] = tok / dev * self.fpt / self.peak
            out["mfu_model_with_data"] = tok / total * self.fpt / self.peak
        a = self.analysis or {}
        if a.get("flops"):
            # cost_analysis describes the per-device (partitioned) program
            out["xla_flops_per_device"] = a["flops"]
            if self.peak:
                out["mfu_xla"] = a["flops"] / dev / (self.peak / self.n_dev)
        if a.get("bytes_accessed"):
            out["achieved_hbm_gbps_xla"] = a["bytes_accessed"] / dev / 1e9
            if pk:
                out["pct_peak_hbm_bw"] = 100 * out["achieved_hbm_gbps_xla"] / pk["hbm_gbps"]
        return out

    def _compiled_section(self, pk, timing) -> dict:
        a = dict(self.analysis or {})
        if not a:
            return {"error": self.sections_errors.get("compiled_step", "not analysed")}
        tok = self.tokens_per_step
        a["model_flops_per_token"] = self.fpt
        if a.get("flops") and tok:
            # per-device flops x devices / global tokens
            xla_global = a["flops"] * self.n_dev
            a["xla_flops_per_token"] = xla_global / tok
            a["xla_over_model"] = xla_global / tok / self.fpt if self.fpt else None
            ga = int(getattr(self.tcfg, "grad_accum", 1) or 1)
            if ga > 1 and a.get("hlo_stats", {}).get("while", 0) and a["xla_over_model"]:
                # the microbatch loop is a while: XLA's cost analysis counts its body once
                a["grad_accum"] = ga
                a["xla_over_model_x_grad_accum"] = a["xla_over_model"] * ga
        if pk and a.get("flops") and a.get("bytes_accessed"):
            ai = a["flops"] / a["bytes_accessed"]
            a["arithmetic_intensity"] = ai
            a["ridge_point"] = pk["ridge_flops_per_byte"]
            a["t_compute_lb_ms"] = a["flops"] / (pk["tflops"] * 1e12) * 1e3
            a["t_memory_lb_ms"] = a["bytes_accessed"] / (pk["hbm_gbps"] * 1e9) * 1e3
            a["verdict"] = ("memory-bound" if ai < pk["ridge_flops_per_byte"] else "compute-bound") + (
                " (by XLA's counts; see the caveats)")
        return a


# ------------------------------------------------------------------------------------------------ hints
def make_hints(R: dict) -> List[dict]:
    """Rule-based: [{impact (0..1, share of the step), title, hint}], largest first."""
    H: List[dict] = []
    step = R.get("step", {})
    tr = R.get("trace", {}) or {}
    comp = R.get("compiled", {}) or {}
    pk = R.get("chip") or {}

    def add(impact, title, hint):
        H.append({"impact": float(impact), "title": title, "hint": hint})

    for k in R.get("kernels", []):
        f = k.get("fwd", {}) or {}
        err = f.get("error") or {}
        if err.get("rel", 0) > 5e-2 or err.get("nonfinite", 0) or (err.get("int_match") is not None and err["int_match"] < 0.95):
            add(1.0, f"kernel {k['kernel']} differs from its reference",
                f"rel err {err.get('rel', 0):.2e}, max abs {err.get('max_abs', 0):.2e}, nonfinite {err.get('nonfinite', 0)}"
                f", integer match {err.get('int_match')}: is the kernel wrong? (tolerance of its unit test?)")
    total = tr.get("device_step_ms") or 0
    host = (step.get("data_wait_s") or 0) + (step.get("dispatch_s") or 0)
    dev = (total / 1e3) if total else step.get("device_s")
    if dev and host > 0.8 * dev:
        add(min(1.0, host / dev - 0.3), f"host work {host * 1e3:.1f} ms per step vs device step {dev * 1e3:.1f} ms",
            f"data wait {step.get('data_wait_s', 0) * 1e3:.1f} ms + dispatch {step.get('dispatch_s', 0) * 1e3:.1f} ms: "
            + ("HOST-BOUND (the device idles between steps)" if host > dev else "close to host-bound (little slack)")
            + ". Python dispatch of the whole state tree, the input pipeline, or logging; bigger per-step work "
              "(batch, grad_accum) amortises it. Note the window steps are synchronous.")
    if tr.get("ok") and total:
        cats = {c["category"]: c for c in tr["categories"]}
        for c in tr.get("collectives", []):
            if c["pct"] >= 3:
                ov = c.get("overlap_pct")
                add(c["pct"] / 100, f"{c['kind']} {c['pct']:.0f}% of the step",
                    f"{c['ms_per_step']:.1f} ms/step in {c['calls_per_step']:.0f} calls"
                    + (f", {ov:.0f}% of its in-flight time overlapped with compute" if ov is not None else ", synchronous (not overlapped)")
                    + ". Check the data-parallel gradient all-reduce: bf16 gradients, fewer/larger buckets, "
                      "overlap with the backward (XLA latency-hiding scheduler flags), grad accumulation.")
        for p in tr.get("pallas", []):
            if p["pct"] >= 3:
                add(p["pct"] / 100, f"Pallas kernel {p['kernel']} {p['pct']:.0f}% of the step",
                    f"{p['ms_per_step']:.1f} ms/step ({p['calls_per_step']:.0f} calls). See the kernel benchmark "
                    "table for its % of the MXU / HBM roofline.")
        idle = cats.get("idle gaps in step", {})
        if idle.get("pct", 0) >= 5:
            add(idle["pct"] / 100, f"idle gaps {idle['pct']:.0f}% inside the device step",
                "the device waits between ops (DMA/infeed stalls, small ops, sync points): host/data bound or "
                "launch-bound small ops; see the trace for the gaps")
        cp = cats.get("copy/layout", {})
        if cp.get("pct", 0) >= 5:
            add(cp["pct"] / 100, f"copies / transposes {cp['pct']:.0f}% of the step",
                "layout changes between ops (padding to (8,128) tiles, transposes around kernels): check the top "
                "ops table for copy ops and the shapes feeding Pallas kernels")
        ot = cats.get("other fusion/elementwise", {})
        if ot.get("pct", 0) >= 15:
            add(ot["pct"] / 100, f"elementwise / reduction fusions {ot['pct']:.0f}% of the step",
                "memory-bound VPU work (norms, activations, softmax, optimizer): fuse, keep in bf16, check the "
                "optimizer scope and top ops")
        mm = cats.get("matmul", {})
        mfu = step.get("mfu_model")
        if mm and mfu is not None and mfu < 0.4 and mm.get("pct", 0) < 55:
            add(1 - mm["pct"] / 100, f"matmuls only {mm['pct']:.0f}% of device time (MFU {100 * mfu:.0f}%)",
                "the rest of the step is not on the MXU: see the categories above")
        elif mm and mfu is not None and mfu < 0.35 and mm.get("pct", 0) >= 55:
            add(0.5 * mm["pct"] / 100, f"matmul time is high ({mm['pct']:.0f}%) but MFU is {100 * mfu:.0f}%",
                "small or badly shaped matmuls (dims not multiples of 128/256), f32 matmuls, or padding; check "
                "d_model / ffn / head dims, and the compute dtype")
        sc = {s["scope"]: s for s in tr.get("scopes", [])}
        if sc:
            top = [s for s in tr["scopes"] if s["scope"] != "(no scope)"][:1]
            if top and top[0]["pct"] >= 25:
                s = top[0]
                add(s["pct"] / 100 * 0.6, f"scope '{s['scope']}' {s['pct']:.0f}% of the step",
                    f"fwd {s['fwd_ms']:.1f} ms + bwd {s['bwd_ms']:.1f} ms per step: the biggest named scope")
    rc = R.get("recompiles", {})
    if rc.get("recompiles_after_first_step", 0) > 0:
        add(0.3, f"{rc['recompiles_after_first_step']} recompile(s) after the first step",
            "a changing static argument or input shape recompiles the step; see the recompile table "
            "(shapes of each trigger); eval/revive/diag variants compile once each by design")
    for m in R.get("memory", [])[:1]:
        if m.get("limit_gb") and m.get("peak_gb"):
            frac = m["peak_gb"] / m["limit_gb"]
            mfu = step.get("mfu_model")
            if frac < 0.35 and (mfu is None or mfu < 0.5):
                add(0.2, f"peak HBM {m['peak_gb']:.1f} of {m['limit_gb']:.1f} GB ({100 * frac:.0f}%)",
                    "per-chip micro-batch is probably too small for the MXU: raise the batch / lower grad_accum")
            elif frac > 0.92:
                add(0.2, f"peak HBM {m['peak_gb']:.1f} of {m['limit_gb']:.1f} GB ({100 * frac:.0f}%)",
                    "close to the limit: XLA may be rematerialising or the run may OOM at a new shape")
    ratio = comp.get("xla_over_model_x_grad_accum") or comp.get("xla_over_model")
    if ratio:
        if ratio < 0.8 or ratio > 1.25:
            direction = ("UNDER-counts (XLA sees more FLOPs than the formula)" if ratio > 1 else
                         "OVER-counts (the formula has more FLOPs than XLA sees)")
            extra = (" Pallas kernels / while bodies are not in XLA's number, so a ratio below 1 is expected "
                     "with fused attention / CE / slab kernels." if ratio < 1 else
                     " the forward recompute of remat, optimizer and non-matmul FLOPs are in XLA's count, not in 6N.")
            add(0.05, f"MFU formula {direction}: XLA / model = {ratio:.2f}", extra.strip())
    if comp.get("verdict", "").startswith("memory"):
        add(0.3, "step is memory-bound by XLA's counts",
            f"arithmetic intensity {comp['arithmetic_intensity']:.0f} FLOP/B < ridge {comp['ridge_point']:.0f}; "
            f"HBM time lower bound {comp['t_memory_lb_ms']:.0f} ms vs compute {comp['t_compute_lb_ms']:.0f} ms "
            "(bytes accessed overcounts fused reuse)")
    low = sorted([k for k in R.get("kernels", []) if (k.get("fwd") or {}).get("pct_roofline") is not None
                  and k["fwd"]["pct_roofline"] < 25 and k.get("count", 0) and k["fwd"].get("kernel_ms", 0) >= 0.05],
                 key=lambda k: -k["fwd"]["kernel_ms"] * k.get("count", 1))[:4]
    for k in low:
        f = k["fwd"]
        if True:
            add(0.05, f"kernel {k['kernel']} at {f['pct_roofline']:.0f}% of its roofline",
                f"{f.get('kernel_ms', 0):.3f} ms; {f.get('tflops', 0) or 0:.1f} TFLOP/s ({f.get('pct_peak_flops', 0) or 0:.0f}% of peak), "
                f"{f.get('gbps', 0):.0f} GB/s ({f.get('pct_peak_bw', 0) or 0:.0f}% of peak); "
                + (f"x{f['speedup']:.2f} vs reference" if f.get("speedup") else "no reference"))
        if f.get("speedup") is not None and f["speedup"] < 1.0:
            add(0.15, f"kernel {k['kernel']} is SLOWER than its XLA reference (x{f['speedup']:.2f})",
                f"{f['kernel_ms']:.3f} ms vs {f['ref_ms']:.3f} ms at {k.get('sig')}")
    for k, v in (R.get("errors") or {}).items():
        add(0.0, f"section '{k}' failed", v)
    H.sort(key=lambda h: -h["impact"])
    return H


# ------------------------------------------------------------------------------------------------ rendering
def _fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        if abs(x) >= 1e9:
            return f"{x:.3g}"
        return f"{x:.{nd}f}"
    return str(x)


def _table(headers: List[str], rows: List[list]) -> str:
    if not rows:
        return "(none)\n"
    s = "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s


def render_markdown(R: dict) -> str:
    L: List[str] = []
    A = L.append
    A(f"# perfdebug report ({R.get('created')})\n")
    A(f"JAX {R.get('jax')}, {R.get('device_kind')} x {R.get('devices')} ({R.get('processes')} process(es), "
      f"{R.get('local_devices')} local), platform {R.get('platform')}. Window: {R['options']['warmup']} warm-up steps, "
      f"{R['options']['window']} measured.\n")
    if R.get("chip"):
        c = R["chip"]
        A(f"Chip peak ({c['device_kind']}): {c['tflops']:.0f} bf16 TFLOP/s, {c['hbm_gbps']:.0f} GB/s HBM, "
          f"{c['hbm_gb']:.0f} GB HBM, ridge point {c['ridge_flops_per_byte']:.0f} FLOP/byte.\n")
    # hints first would hide the numbers; the spec says the report ENDS with them, so they are last.
    st = R.get("step", {})
    A("## 1. Compiled train step\n")
    cp = R.get("compiled", {})
    if "error" in cp or "compile_s" not in cp:
        A(f"not analysed: {cp.get('error', '-')}\n")
    else:
        rc0 = R.get("recompiles", {}) or {}
        A(f"- compile time of the train step: **{_fmt(rc0.get('largest_compile_s'), 1)} s** (XLA backend compile of the "
          f"largest program, measured on the first step; the first step in the loop took "
          f"{_fmt(st.get('first_step_dispatch_s'), 1)} s with tracing and dispatch). The AOT lower + compile used for the "
          f"numbers below ({cp['lower_s']:.1f} s + {cp['compile_s']:.1f} s) runs after it and is served from the compilation "
          f"cache, so it is not the real compile time.")
        A(f"- static args of the analysed step: {cp.get('static_kwargs')}")
        A(f"- cost_analysis (per device): flops {_fmt(cp.get('flops'))}, bytes accessed {_fmt(cp.get('bytes_accessed'))}, "
          f"transcendentals {_fmt(cp.get('transcendentals'))}")
        mem = cp.get("memory", {})
        if "error" not in mem:
            A("- memory_analysis: " + ", ".join(f"{k.replace('_size_in_bytes', '')} {v / 1e9:.2f} GB" for k, v in mem.items()))
        hs = cp.get("hlo_stats", {})
        A(f"- HLO: {hs.get('instructions')} instructions, {hs.get('fusions')} fusions, {hs.get('while')} while loops, "
          f"{hs.get('pallas_custom_calls')} Pallas custom calls, collectives {hs.get('collectives')}")
        if cp.get("xla_flops_per_token"):
            A(f"- FLOPs per token: model formula (train.py, 6N + attention) {cp['model_flops_per_token']:.4g}; XLA "
              f"{cp['xla_flops_per_token']:.4g} (= per-device flops x {R['devices']} devices / global tokens); "
              f"XLA / model = **{cp['xla_over_model']:.3f}**")
        if cp.get("xla_over_model_x_grad_accum"):
            A(f"- grad_accum = {cp['grad_accum']}: the microbatch while loop is counted once by XLA; x{cp['grad_accum']} gives "
              f"XLA / model = **{cp['xla_over_model_x_grad_accum']:.3f}** (this is the comparable ratio)")
        if cp.get("arithmetic_intensity"):
            A(f"- arithmetic intensity {cp['arithmetic_intensity']:.0f} FLOP/B vs ridge point {cp['ridge_point']:.0f}: "
              f"**{cp['verdict']}**; lower bounds: compute {cp['t_compute_lb_ms']:.1f} ms, HBM {cp['t_memory_lb_ms']:.1f} ms")
        A("- caveats: cost_analysis is the per-device program; Pallas custom calls count 0 FLOPs unless they carry a "
          "CostEstimate (so XLA MFU understates with fused attention / CE / slab kernels); a while / scan body "
          "(grad_accum, lax.map) may be counted once; bytes accessed counts every fusion's operands and overcounts reuse.")
        A("- optimized HLO: hlo_optimized.txt; for every pass use XLA_FLAGS=\"--xla_dump_to=/dev/shm/xla_dump "
          "--xla_dump_hlo_as_text\" (and --xla_dump_hlo_pass_re=.* for each pass).\n")
    A("## 2. Step timing of the window\n")
    if "error" in st or "n" not in st:
        A(str(st.get("error", "-")) + "\n")
    else:
        A(_table(["metric", "value"], [
            ["steps measured", st["n"]],
            ["tokens per step (global)", st["tokens_per_step"]],
            ["data wait (host, per step)", f"{st['data_wait_s'] * 1e3:.1f} ms"],
            ["dispatch (host call time)", f"{st['dispatch_s'] * 1e3:.1f} ms"],
            ["device step (dispatch to ready)", f"{st['device_s'] * 1e3:.1f} ms (min {st['device_s_min'] * 1e3:.1f}, max {st['device_s_max'] * 1e3:.1f})"],
            ["tokens/s (device)", f"{st['tokens_per_s_device']:.0f}"],
            ["tokens/s (with data wait)", f"{st['tokens_per_s_with_data']:.0f}"],
            ["MFU (model formula, device time)", _fmt(100 * st['mfu_model'], 1) + " %" if "mfu_model" in st else "-"],
            ["XLA MFU (cost_analysis flops)", _fmt(100 * st['mfu_xla'], 1) + " %" if "mfu_xla" in st else "-"],
            ["achieved HBM GB/s (XLA bytes accessed)", _fmt(st.get("achieved_hbm_gbps_xla"), 0)
             + (f" ({st['pct_peak_hbm_bw']:.0f} % of peak)" if "pct_peak_hbm_bw" in st else "")],
        ]))
    A("## 3. Profiler trace summary\n")
    tr = R.get("trace", {})
    if not tr.get("ok"):
        A(f"No summary: {tr.get('error')}. {tr.get('notes')}. The raw trace is in `trace/`.\n")
    else:
        A(f"Source: {tr.get('source', 'events')}. Step module `{tr['step_module']}` x {tr['n_steps']}: device step "
          f"{tr['device_step_ms']:.2f} ms, busy {tr['busy_ms']:.2f} ms. Scope names joined through the HLO: {tr['hlo_joined']}.\n")
        A("### Time per category (per step)\n")
        A(_table(["category", "ms", "% of step", "ops"], [[c["category"], f"{c['ms_per_step']:.2f}", f"{c['pct']:.1f}",
                                                           f"{c['n_per_step']:.0f}"] for c in tr["categories"]]))
        if tr["collectives"]:
            A("### Collectives\n")
            A(_table(["kind", "ms/step (exposed op time)", "% of step", "calls", "in-flight ms", "overlapped with compute"],
                     [[c["kind"], f"{c['ms_per_step']:.2f}", f"{c['pct']:.1f}", f"{c['calls_per_step']:.0f}",
                       f"{c['inflight_ms_per_step']:.2f}", _fmt(c["overlap_pct"], 0) + " %" if c["overlap_pct"] is not None else "n/a (sync)"]
                      for c in tr["collectives"]]))
        if tr["pallas"]:
            A("### Pallas kernels (device time)\n")
            A(_table(["kernel", "ms/step", "% of step", "calls/step"],
                     [[p["kernel"], f"{p['ms_per_step']:.2f}", f"{p['pct']:.1f}", f"{p['calls_per_step']:.0f}"] for p in tr["pallas"]]))
        A("### Top 25 ops\n")
        A(_table(["op", "ms/step", "% of step", "calls (window)", "category", "scope", "what"],
                 [[o["pallas"] or o["name"], f"{o['ms_per_step']:.2f}", f"{o['pct']:.1f}", o["n"], o["cat"], o["scope"],
                   (o["long"] or "").replace("|", "/")[:90]] for o in tr["top_ops"]]))
        A("### Time per named scope (per step)\n")
        A(_table(["scope", "fwd ms", "bwd ms (transpose)", "% of step"],
                 [[s["scope"], f"{s['fwd_ms']:.2f}", f"{s['bwd_ms']:.2f}", f"{s['pct']:.1f}"] for s in tr["scopes"]]))
        A("Modules: " + ", ".join(f"{m['name']} x{m['count']} ({m['total_ms']:.0f} ms)" for m in tr.get("modules", [])) + "\n")
    A("## 4. Recompiles and memory\n")
    rc = R.get("recompiles", {})
    A(f"Backend compiles seen: {rc.get('backend_compiles')} ({_fmt(rc.get('backend_compile_s'), 1)} s); compiles at step >= 1 "
      f"(i.e. after the first step): **{rc.get('recompiles_after_first_step')}**.\n")
    if rc.get("compiling_logs"):
        A(_table(["step", "what was compiled (jax_log_compiles)"],
                 [[l["step"], l["msg"][:300].replace("|", "/").replace("\n", " ")] for l in rc["compiling_logs"][:20]]))
    if rc.get("cache_miss_logs"):
        A("Cache-miss explanations after the first step (jax_explain_cache_misses):\n")
        A(_table(["step", "why"], [[l["step"], l["msg"][:400].replace("|", "/").replace("\n", " ")]
                                   for l in rc["cache_miss_logs"][:12]]))
    A(_table(["device", "peak HBM GB", "in use GB", "limit GB", "peak %"],
             [[m["device"], f"{m['peak_gb']:.2f}", f"{m['in_use_gb']:.2f}", f"{m['limit_gb']:.2f}",
               f"{100 * m['peak_gb'] / m['limit_gb']:.0f}" if m["limit_gb"] else "-"] for m in R.get("memory", [])]))
    A("Device memory profile: memory.prof (`pprof -http=: memory.prof`).\n")
    A("## 5. Kernel registry micro-benchmarks (process 0, one device, local arrays)\n")
    ks = R.get("kernels", [])
    if not ks:
        A("No registered kernel was traced in this run (or the benchmark failed).\n")
    else:
        rows = []
        for k in ks:
            for mode in ("fwd", "fwd_bwd"):
                f = k.get(mode)
                if not f:
                    continue
                if "error_text" in f:
                    rows.append([k["kernel"], mode, k.get("sig", ""), "ERROR", f["error_text"][:100], "", "", "", ""])
                    continue
                e = f.get("error") or {}
                ge = f.get("grad_error") or {}
                rows.append([k["kernel"], mode, k.get("sig", ""), f"{f['kernel_ms']:.3f}",
                             _fmt(f.get("ref_ms"), 3), _fmt(f.get("speedup"), 2),
                             f"{_fmt(f.get('tflops'), 1)} ({_fmt(f.get('pct_peak_flops'), 0)}%)",
                             f"{_fmt(f.get('gbps'), 0)} ({_fmt(f.get('pct_peak_bw'), 0)}%)",
                             (f"rel {e['rel']:.1e} abs {e['max_abs']:.1e}" + (f" int {e['int_match']:.3f}" if e.get("int_match") is not None else "")
                              if "rel" in e else str(e.get("error", "-"))) + (f"; grad rel {ge['rel']:.1e}" if "rel" in ge else "")
                             + (f" ({f['ref_error'][:90]})" if f.get("ref_error") else "")])
            if "error" in k and "fwd" not in k:
                rows.append([k["kernel"], "-", k.get("sig", ""), "ERROR", k["error"][:100], "", "", "", ""])
        A(_table(["kernel", "mode", "signature", "kernel ms", "ref ms", "speedup", "TFLOP/s (% peak)", "GB/s (% peak)",
                  "error vs reference"], rows))
        A("Timing = median of N calls each followed by block_until_ready (includes ~0.1 ms dispatch); FLOPs from the "
          "flops hook (useful FLOPs) or the reference's XLA cost analysis; GB/s = input + output (+ cotangent / "
          "gradient) bytes. fwd_bwd = value_and_grad of sum(out * cotangent).\n")
    A("## 6. Hints (ranked by share of the step)\n")
    for i, h in enumerate(R.get("hints", []), 1):
        A(f"{i}. **{h['title']}** - {h['hint']}")
    if not R.get("hints"):
        A("(nothing stands out)")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ CLI
_KERNEL_MODULES = ("attention_pallas", "attention", "ce_pallas", "router_pallas", "slab_router_pallas", "topk_pallas",
                   "slab_kernel", "d4_kernels", "compressed_attention")


def _import_kernel_modules() -> None:
    import importlib

    for m in _KERNEL_MODULES:
        try:
            importlib.import_module(f"memory_pool_model.{m}")
        except Exception as e:
            print(f"perfdebug: could not import {m}: {type(e).__name__}: {e}", file=sys.stderr)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m memory_pool_model.perfdebug", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kernels", help="benchmark the registered kernels outside training (sets MP_DEBUG=1)")
    k.add_argument("--only", help="one kernel name")
    k.add_argument("--signatures", help="kernel_signatures.json (default: MP_DEBUG_DIR/kernel_signatures.json if it exists)")
    k.add_argument("--defaults", action="store_true", help="ignore recorded signatures, use kernel_refs.DEFAULT_SIGS")
    k.add_argument("--reps", type=int, default=None)
    k.add_argument("--no-grad", action="store_true", help="forward only")
    k.add_argument("--max-per-kernel", type=int, default=4)
    k.add_argument("--list", action="store_true", help="list the registered kernels and exit")
    k.add_argument("--json", help="write the results here")
    s = sub.add_parser("summarize", help="summarize a trace directory (jax.profiler.trace output)")
    s.add_argument("trace_dir")
    s.add_argument("--hlo", help="hlo_optimized.txt of the same program (op names -> named scopes, Pallas names)")
    s.add_argument("--out", help="write summary.json and summary.md here")
    s.add_argument("--top", type=int, default=25)
    sub.add_parser("peaks", help="print the per-chip peak table")
    a = p.parse_args(argv)
    if a.cmd == "peaks":
        print(json.dumps(CHIPS, indent=1))
        c = chip()
        print("this device:", c)
        return 0
    if a.cmd == "summarize":
        hlo = open(a.hlo).read() if a.hlo else None
        r = summarize_trace(a.trace_dir, hlo, a.top)
        R = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "trace": r, "options": {"warmup": "-", "window": "-"},
             "step": {"error": "offline summary"}, "compiled": {"error": "offline summary"}, "hints": []}
        R["hints"] = make_hints(R)
        txt = render_markdown(R)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            json.dump(r, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
            open(os.path.join(a.out, "summary.md"), "w").write(txt)
        print(txt)
        return 0 if r.get("ok") else 1
    # kernels
    enable()
    _import_kernel_modules()
    if a.list:
        for n in sorted(_KERNELS):
            print(n)
        return 0
    sigs = None
    path = a.signatures or os.path.join(out_dir(), "kernel_signatures.json")
    if not a.defaults and os.path.exists(path):
        sigs = json.load(open(path))
        print(f"using the signatures recorded in {path}")
    res = benchmark_kernels(only=a.only, reps=a.reps, grad=not a.no_grad, use_defaults=a.defaults, sigs=sigs,
                            traced_only=False, max_per_kernel=a.max_per_kernel,
                            defaults_if_missing=True)
    R = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "kernels": res, "chip": chip(), "options": {"warmup": "-", "window": "-"}}
    md = render_markdown({**R, "step": {"error": "-"}, "compiled": {"error": "-"}, "trace": {"ok": False, "error": "-"},
                          "hints": [h for h in make_hints({"kernels": res, "chip": R["chip"]})], "recompiles": {}, "memory": []})
    print(md[md.index("## 5."):])
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    # `python -m` runs this file as __main__; the kernel modules import it as memory_pool_model.perfdebug and register
    # there: run the CLI of that one copy, or the registry it reads would be empty
    from memory_pool_model.perfdebug import main as _main

    sys.exit(_main())
