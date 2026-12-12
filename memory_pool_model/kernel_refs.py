"""Reference implementations, input builders and comparison hooks for the kernels registered with
perfdebug.kernel (MP_DEBUG=1). Nothing here is imported unless a debug run benchmarks the kernels, or
`python -m memory_pool_model.perfdebug kernels` runs.

The references are the ones the unit tests already use (tests/test_ce_pallas.py, test_attention.py,
test_memory_pool.py, test_compressed_attention.py, test_slab_pool.py, test_slab_router.py), copied here because tests
are not importable; each takes the SAME arguments as its kernel and returns the same structure. An entry of REFS:

    "reference": f(**args) -> outputs like the kernel's        (the correctness + speed baseline)
    "inputs":    f(args: dict, key) -> args                    (valid values where random ones are not: indices,
                                                                 plans, unit-norm keys, ...)
    "compare":   f(kernel_out, ref_out) -> {"max_abs": .., "rel": .., ...}   (default: leafwise, see perfdebug)
    "flops":     f(args: dict) -> forward FLOPs                (default: the reference's XLA cost analysis)
    "grad":      False to skip the backward benchmark
    "grad_error": False to time the backward but not compare its gradients (kernels that select by top-k)
    "shard":     {arg name: axis}: arguments whose axis is split over the data-parallel devices when the call
                 carried a mesh (the kernel then ran per device; the recorded shape is the global one)

Registered kernels use perfdebug.kernel(NAME); the entry here with the same NAME is used unless the decorator is
given its own reference / flops / inputs.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np


# ------------------------------------------------------------------------------------------- attention_pallas
def _causal_softmax(q, k, v):
    """q, k, v [B, T, H, d] (q already scaled) -> [B, T, H, d]; float32 softmax."""
    T = q.shape[1]
    s = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32))
    s = jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -jnp.inf)
    return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, -1), v.astype(jnp.float32)).astype(q.dtype)


def attention_ref(q, k, v, dp_mesh="", interpret=False):  # causal_attention (4-D)
    return _causal_softmax(q, k, v)


def attention_flat_ref(q, k, v, head_dim, dp_mesh="", interpret=False):  # causal_attention_flat
    B, T, HD = q.shape
    f = lambda x: x.reshape(B, T, HD // head_dim, head_dim)
    return _causal_softmax(f(q), f(k), f(v)).reshape(B, T, HD)


def attention_inputs(args, key):
    d = args.get("head_dim") or args["q"].shape[-1]
    args["q"] = args["q"] * (d ** -0.5)  # the kernels take q already scaled
    return args


def attention_flops(args):
    q = args["q"]
    B, T = q.shape[0], q.shape[1]
    D = q.shape[2] * (q.shape[3] if q.ndim == 4 else 1)
    return 2 * B * T * T * D  # causal: half of (2 matmuls x 2 flops x T^2 x D)


# ------------------------------------------------------------------------------------------- ce_pallas
def ce_ref(x, embedding, targets, *, tb=512, vb=1024, tb_bwd=512, vb_bwd=1024, compute_dtype="bfloat16",
           interpret=False, mesh=None):
    import optax

    lead = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    t = targets.reshape(-1)
    logits = jnp.dot(x.astype(jnp.dtype(compute_dtype)), embedding.astype(jnp.dtype(compute_dtype)).T,
                     preferred_element_type=jnp.float32)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, t)
    return (ce.reshape(lead), (logits.argmax(-1) == t).astype(jnp.float32).reshape(lead),
            jax.lax.stop_gradient(jnp.max(jnp.abs(logits), -1)).reshape(lead))  # the kernel is differentiable through the loss only


def ce_inputs(args, key):
    V = args["embedding"].shape[0]
    args["embedding"] = args["embedding"] * 0.3
    args["targets"] = jax.random.randint(key, args["targets"].shape, 0, V).astype(args["targets"].dtype)
    return args


def ce_flops(args):
    n = int(np.prod(args["x"].shape[:-1]))
    return 2 * n * args["x"].shape[-1] * args["embedding"].shape[0]


# ------------------------------------------------------------------------------------------- topk_pallas
def topk_ref(x, k, interpret=False):
    return jax.lax.top_k(jax.lax.stop_gradient(x), k)


# ------------------------------------------------------------------------------------------- router_pallas
def _unit(x):
    return x / jnp.linalg.norm(x, axis=-1, keepdims=True)


def router_inputs(args, key):
    args["q"], args["keys"] = _unit(args["q"]), _unit(args["keys"])
    for name, val in (("t", 12.0), ("scale", 0.1)):
        if name in args and hasattr(args[name], "shape"):
            args[name] = jnp.asarray(val, args[name].dtype)
    if "seed" in args and hasattr(args["seed"], "shape"):
        args["seed"] = jnp.asarray(1234, args["seed"].dtype)
    return args


def router_ref(q, keys, t, seed, scale, k, clean, noisy, mesh="", interpret=False):
    """The XLA router of tests/test_memory_pool.py::test_fused_router_matches_xla, with the kernel's own noise.
    Returns (idx, sub_scores, sel_scores, member_sum, p_sum) (the kernel's 6th output, `agree`, is not compared)."""
    from .router_pallas import router_noise

    G, M, _ = q.shape
    n = keys.shape[1]
    noise = scale * router_noise(seed, G, M, n) if noisy else 0.0
    cos = jnp.einsum("gmd,gnd->gmn", q, keys, precision=jax.lax.Precision.HIGHEST)
    scores = cos * t
    sel = jax.lax.stop_gradient(scores + noise)
    idx = jax.lax.top_k(sel, k)[1]
    kth = jax.lax.top_k(jax.lax.stop_gradient(scores), k)[0][..., -1:]
    sub = jnp.take_along_axis(scores, idx, -1)
    return (idx, sub, jnp.take_along_axis(sel, idx, -1), (scores >= kth).sum(1),
            jax.nn.softmax(cos * jax.lax.stop_gradient(t), -1).sum(1))


def router_compare(out, ref):
    return _compare_leaves(out[:len(ref)], ref, tie_tolerant=True)


def router_flops(args):
    G, M, d = args["q"].shape
    return 2 * G * M * args["keys"].shape[1] * d


# ------------------------------------------------------------------------------------------- slab_router_pallas
def slab_route_ref(h, w, bias, k, mesh=""):
    from .slab_router_pallas import slab_route_xla

    return slab_route_xla(h, w, bias, k)


def slab_route_inputs(args, key):
    d = args["h"].shape[-1]
    args["w"] = args["w"] * d ** -0.5
    args["bias"] = args["bias"] * 0.1
    return args


def slab_route_flops(args):
    return 2 * args["h"].shape[0] * args["h"].shape[1] * args["w"].shape[1]


def slab_route_compare(out, ref):
    # picks may differ on near-ties (packed keys): compare the sets of ids per token, and the p_sum
    ids, picked, p = out
    rids, _, rp = ref
    same = jnp.mean(jnp.all(jnp.sort(ids, -1) == jnp.sort(rids, -1), -1).astype(jnp.float32))
    r = _compare_leaves((p,), (rp,))
    r["picks_same_set"] = float(same)
    return r


# ------------------------------------------------------------------------------------------- slab_kernel
def slab_attend_ref(q, keys, values, scale):
    s = jnp.einsum("scd,sdr->scr", q, keys.astype(jnp.bfloat16)).astype(jnp.float32)
    p = jax.nn.softmax(s * scale, axis=-1)
    return jnp.einsum("scr,srv->scv", p.astype(jnp.bfloat16), values.astype(jnp.bfloat16))


def slab_attend_inputs(args, key):
    args["q"] = args["q"].astype(jnp.bfloat16)
    args["keys"] = args["keys"].astype(jnp.bfloat16)
    args["values"] = args["values"] * 0.1
    return args


def slab_attend_flops(args):
    S, C, dk = args["q"].shape
    R, dv = args["values"].shape[1:]
    return 2 * S * C * R * (dk + dv)


def _exact_assignments(q, slab, keys, values, scale):
    """Per-assignment exact softmax(q . keys[slab]) @ values[slab] in float32 (the reference of test_slab_pool.py::
    test_dropless_kernel_matches_exact_reference), 64 assignments at a time (the gathered slabs are large)."""
    dk = keys.shape[1]

    def one(args):
        qa, i = args
        s = jnp.einsum("d,dr->r", qa.astype(jnp.float32), keys[i].astype(jnp.float32)) * scale
        return jax.nn.softmax(s) @ values[i].astype(jnp.float32)

    return jax.lax.map(jax.checkpoint(one), (q, slab), batch_size=64)


def ragged_ref(q, inv, starts16, counts, dest, keep, keys, values, scale, T, J):
    slab = jnp.clip(dest // (J * T), 0, keys.shape[0] - 1)  # dest = slab * slots + position, slots = J * T
    o = _exact_assignments(q, slab, keys, values, scale)
    return jnp.where(keep[:, None], o, 0).astype(jnp.bfloat16)


def tiles_ref(q, inv, tables, total, dest, keep, keys, values, scale, T, NT):
    slab = jnp.clip(tables[0][jnp.clip(dest // T, 0, NT - 1)], 0, keys.shape[0] - 1)  # the tile's slab
    o = _exact_assignments(q, slab, keys, values, scale)
    return jnp.where(keep[:, None], o, 0).astype(jnp.bfloat16)


def _slab_ids(key, A, S):
    z = jax.random.normal(key, (A,))
    return jnp.clip((jnp.abs(z) * S / 3).astype(jnp.int32), 0, S - 1)  # crowded low ids, empty high ones


def ragged_inputs(args, key):
    from .slab_kernel import ragged_plan

    A, S = args["q"].shape[0], args["keys"].shape[0]
    T, J = int(args["T"]), int(args["J"])
    inv, starts16, cnt, dest, keep, _ = ragged_plan(_slab_ids(key, A, S), S, J * T, T)
    args.update(inv=inv, starts16=starts16, counts=cnt, dest=jnp.where(keep, dest, 0), keep=keep)
    args["q"] = args["q"].astype(jnp.bfloat16)
    args["keys"] = args["keys"].astype(jnp.bfloat16)
    args["values"] = (args["values"] * 0.1).astype(args["values"].dtype)
    return args


def tiles_inputs(args, key):
    from .slab_kernel import ragged_tile_plan

    A, S = args["q"].shape[0], args["keys"].shape[0]
    T = int(args["T"])
    slots = max(T, math.ceil(A / S * 4.0 / T) * T)
    inv, tables, total, NT, dest, keep, _ = ragged_tile_plan(_slab_ids(key, A, S), S, S, slots, T)
    args.update(inv=inv, tables=tables, total=total, dest=dest, keep=keep, NT=int(NT))
    args["q"] = args["q"].astype(jnp.bfloat16)
    args["keys"] = args["keys"].astype(jnp.bfloat16)
    args["values"] = (args["values"] * 0.1).astype(args["values"].dtype)
    return args


def slab_ragged_flops(args):
    A, dk = args["q"].shape
    R, dv = args["values"].shape[1:]
    return 2 * A * R * (dk + dv)  # the kept assignments (an upper bound)


# ------------------------------------------------------------------------------------------- D4 attention
def d4_dense(q, ke, ve, kw, vw, m, W, dp_mesh=""):
    """One softmax over [entries (entry j visible from j m + m - 1) | window (t - W < s <= t) | zero sink], float32
    (tests/test_compressed_attention.py::_d4_dense). q [B, H, T, dh], ke / ve [B, H, T // m, dh], kw / vw [B, H, T, dh]."""
    hi = jax.lax.Precision.HIGHEST
    q, ke, ve, kw, vw = (x.astype(jnp.float32) for x in (q, ke, ve, kw, vw))
    T, N = q.shape[2], ke.shape[2]
    t = jnp.arange(T)
    vis = jnp.arange(N)[None] < (t[:, None] + 1) // m
    loc = (t[None, :] <= t[:, None]) & (t[None, :] > t[:, None] - W)
    sg = jnp.where(vis, jnp.einsum("bhtd,bhnd->bhtn", q, ke, precision=hi), -1e30)
    sl = jnp.where(loc, jnp.einsum("bhtd,bhsd->bhts", q, kw, precision=hi), -1e30)
    p = jax.nn.softmax(jnp.concatenate([sg, sl, jnp.zeros(q.shape[:3] + (1,))], -1), -1)
    return (jnp.einsum("bhtn,bhnd->bhtd", p[..., :N], ve, precision=hi)
            + jnp.einsum("bhts,bhsd->bhtd", p[..., N:N + T], vw, precision=hi))


def d4_inputs(args, key):
    args["q"] = args["q"] * (args["q"].shape[-1] ** -0.5)
    return args


def d4_flops(args):
    B, H, T, dh = args["q"].shape
    N = args["ke"].shape[2]
    W = int(args["W"])
    return 4 * B * H * T * dh * (N // 2 + min(W, T))  # QK and PV; a query sees half the entries on average


# ------------------------------------------------------------------------------------------- splash (library kernel)
def splash_ref(q, k, v, dp_mesh="", heads_first=False, window=0):
    if heads_first:
        q, k, v = (x.transpose(0, 2, 1, 3) for x in (q, k, v))
    T = q.shape[1]
    s = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32))
    pos = jnp.arange(T)
    mask = pos[None, :] <= pos[:, None]
    if 0 < window < T:
        mask &= pos[None, :] > pos[:, None] - window
    s = jnp.where(mask, s, -jnp.inf)
    o = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, -1), v.astype(jnp.float32)).astype(q.dtype)
    return o.transpose(0, 2, 1, 3) if heads_first else o


def splash_inputs(args, key):
    d = args["q"].shape[-1]
    args["q"] = args["q"] * d ** -0.5
    return args


# ------------------------------------------------------------------------------------------- comparison
def _compare_leaves(out, ref, tie_tolerant=False):
    """Leafwise comparison of two pytrees: floats by max abs error and relative norm error, integers by the share
    of equal entries. Returns a dict of the worst values."""
    lo, lr = jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(ref)
    res = {"max_abs": 0.0, "rel": 0.0, "int_match": None, "nonfinite": 0}
    if len(lo) != len(lr):
        return {"error": f"output structure differs: {len(lo)} leaves vs {len(lr)} in the reference"}
    for a, b in zip(lo, lr):
        a, b = np.asarray(jax.device_get(a)), np.asarray(jax.device_get(b))
        if a.shape != b.shape:
            return {"error": f"shape {a.shape} vs {b.shape} in the reference"}
        if np.issubdtype(a.dtype, np.floating) or a.dtype.name == "bfloat16":
            a, b = a.astype(np.float32), b.astype(np.float32)
            res["nonfinite"] += int(np.sum(~np.isfinite(a)))
            if a.size:
                res["max_abs"] = max(res["max_abs"], float(np.max(np.abs(a - b))))
                res["rel"] = max(res["rel"], float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)))
        else:
            m = float(np.mean(a == b)) if a.size else 1.0
            res["int_match"] = m if res["int_match"] is None else min(res["int_match"], m)
    return res


REFS = {
    "causal_attention": dict(reference=attention_ref, inputs=attention_inputs, flops=attention_flops,
                             shard={"q": 0, "k": 0, "v": 0}),
    "causal_attention_flat": dict(reference=attention_flat_ref, inputs=attention_inputs, flops=attention_flops,
                                  shard={"q": 0, "k": 0, "v": 0}),
    "splash_causal": dict(reference=splash_ref, inputs=splash_inputs, shard={"q": 0, "k": 0, "v": 0}),
    "linear_cross_entropy": dict(reference=ce_ref, inputs=ce_inputs, flops=ce_flops, shard={"x": 0, "targets": 0}),
    "top_k": dict(reference=topk_ref, grad=False),
    "fused_router": dict(reference=router_ref, inputs=router_inputs, compare=router_compare, flops=router_flops,
                         shard={"q": 1}, grad_error=False),
    "slab_route": dict(reference=slab_route_ref, inputs=slab_route_inputs, flops=slab_route_flops,
                       compare=slab_route_compare, shard={"h": 0}, grad_error=False),
    "slab_attend": dict(reference=slab_attend_ref, inputs=slab_attend_inputs, flops=slab_attend_flops),
    "slab_attend_ragged": dict(reference=ragged_ref, inputs=ragged_inputs, flops=slab_ragged_flops),
    "slab_attend_tiles": dict(reference=tiles_ref, inputs=tiles_inputs, flops=slab_ragged_flops),
    "split_d4_mha": dict(reference=d4_dense, inputs=d4_inputs, flops=d4_flops),
    "splash_d4_mha": dict(reference=d4_dense, inputs=d4_inputs, flops=d4_flops,
                          shard={"q": 0, "ke": 0, "ve": 0, "kw": 0, "vw": 0}),
}


# ------------------------------------------------------------------------------------------------- default shapes
def _a(shape, dtype="float32"):
    return {"kind": "array", "shape": list(shape), "dtype": dtype}


def _s(v):
    return {"kind": "static", "value": v}


def _sig(**args):
    return {"args": args, "n_dev": 1, "count": 0, "traced": False}


# per kernel: signatures used by `perfdebug kernels` when no recorded signature file exists (or with --defaults);
# per-chip shapes of a small training run (chosen so that every kernel's backward also compiles: the CE kernel at D=768
# and the router / slab_route kernels at larger shapes exceeded the 16 MB VMEM at their default tiles on a v4)
DEFAULT_SIGS = {
    "causal_attention": [_sig(q=_a((8, 256, 4, 64), "bfloat16"), k=_a((8, 256, 4, 64), "bfloat16"),
                              v=_a((8, 256, 4, 64), "bfloat16"), dp_mesh=_s(""), interpret=_s(False))],
    "causal_attention_flat": [_sig(q=_a((8, 256, 256), "bfloat16"), k=_a((8, 256, 256), "bfloat16"),
                                   v=_a((8, 256, 256), "bfloat16"), head_dim=_s(64), dp_mesh=_s(""), interpret=_s(False))],
    "splash_causal": [_sig(q=_a((4, 1024, 8, 128), "bfloat16"), k=_a((4, 1024, 8, 128), "bfloat16"),
                           v=_a((4, 1024, 8, 128), "bfloat16"), dp_mesh=_s(""), heads_first=_s(False), window=_s(0))],
    "linear_cross_entropy": [_sig(x=_a((8192, 512), "bfloat16"), embedding=_a((32768, 512)), targets=_a((8192,), "int32"),
                                  compute_dtype=_s("bfloat16"), interpret=_s(False))],
    "top_k": [_sig(x=_a((32768, 512)), k=_s(8), interpret=_s(False))],
    "fused_router": [_sig(q=_a((4, 8192, 32)), keys=_a((4, 1024, 32)), t=_a(()), seed=_a((), "int32"), scale=_a(()),
                          k=_s(8), clean=_s(True), noisy=_s(True), mesh=_s(""), interpret=_s(False))],
    "slab_route": [_sig(h=_a((8192, 1024)), w=_a((1024, 1024)), bias=_a((1024,)), k=_s(8), mesh=_s(""))],
    "slab_attend": [_sig(q=_a((64, 128, 32), "bfloat16"), keys=_a((64, 32, 512), "bfloat16"), values=_a((64, 512, 256)),
                         scale=_s(32 ** -0.5))],
    "slab_attend_ragged": [_sig(q=_a((8192, 32), "bfloat16"), inv=_a((1,), "int32"), starts16=_a((1,), "int32"),
                                counts=_a((1,), "int32"), dest=_a((1,), "int32"), keep=_a((1,), "bool"),
                                keys=_a((64, 32, 512), "bfloat16"), values=_a((64, 512, 256), "bfloat16"),
                                scale=_s(32 ** -0.5), T=_s(128), J=_s(4))],
    "slab_attend_tiles": [_sig(q=_a((8192, 32), "bfloat16"), inv=_a((1,), "int32"), tables={"kind": "opaque", "type": "tuple"},
                               total=_a((1,), "int32"), dest=_a((1,), "int32"), keep=_a((1,), "bool"),
                               keys=_a((64, 32, 512), "bfloat16"), values=_a((64, 512, 256), "bfloat16"),
                               scale=_s(32 ** -0.5), T=_s(128), NT=_s(200))],
    "split_d4_mha": [_sig(q=_a((1, 8, 4096, 128), "bfloat16"), ke=_a((1, 8, 2048, 128), "bfloat16"),
                          ve=_a((1, 8, 2048, 128), "bfloat16"), kw=_a((1, 8, 4096, 128), "bfloat16"),
                          vw=_a((1, 8, 4096, 128), "bfloat16"), m=_s(2), W=_s(128))],
    "splash_d4_mha": [_sig(q=_a((1, 8, 4096, 128), "bfloat16"), ke=_a((1, 8, 2048, 128), "bfloat16"),
                           ve=_a((1, 8, 2048, 128), "bfloat16"), kw=_a((1, 8, 4096, 128), "bfloat16"),
                           vw=_a((1, 8, 4096, 128), "bfloat16"), m=_s(2), W=_s(128))],
}
