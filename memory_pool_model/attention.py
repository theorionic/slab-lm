"""Causal self-attention for the backbone.

Same parameters (query/key/value/out DenseGeneral kernels and biases) and,
with impl="xla", the same arithmetic as Flax's MultiHeadDotProductAttention
with a causal mask, so checkpoints trained with it load unchanged and give
the same outputs. On top of that:

* impl="splash": the Pallas splash-attention kernel on TPU (flash-style: the
  [T, T] score matrix is never stored, so memory grows with T instead of
  T^2; at T=1024 the XLA path's fp32 scores alone are ~10 GB for 12 layers
  at 16 sequences per chip). Under data parallelism it runs per device in a
  shard_map, since XLA cannot partition a Pallas call. Off TPU it falls
  back to the XLA path (MEMPOOL_SPLASH_INTERPRET=1: Pallas interpret mode).
* rope_base > 0: rotary position embedding on queries and keys (Su et al.
  2021) instead of the model's learned position table.
* window > 0: local attention, each query sees the last `window` positions
  (itself included). Splash skips the tiles outside the window, so a long
  sequence costs T * window instead of T^2.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Any

import jax
import jax.numpy as jnp
import flax.linen as nn

from . import perfdebug

# "auto" picks splash on TPU from this sequence length on, and below it the
# fused kernel (attention_pallas.py) when the heads fit its blocks, else XLA.
# 368M model, T = 256, v5e-8: 191 ms per training step with the fused kernel
# against 200 with XLA, and the same eval loss after 1,000 steps (4.000 vs
# 4.013); splash was slower than XLA there
SPLASH_MIN_LEN = 512
SPLASH_BLOCK = 128  # smallest tile; T must be a multiple
# measured on a v5e-8 (368M model): 512-token tiles and the fused backward
# kernel take 274 ms a step at T=1024 against 445 ms with the kernel's
# default 128-token tiles; 1024-token tiles were no faster
SPLASH_TILES = (512, 256, 128)


def _interpret_off_tpu() -> bool:
    """MEMPOOL_SPLASH_INTERPRET=1: run splash in Pallas interpret mode off
    TPU (slow, for tests). Otherwise "splash" means the XLA path there (the
    same function), so CPU samples and GPU benchmarks of a splash-trained
    model run at normal speed."""
    return os.environ.get("MEMPOOL_SPLASH_INTERPRET", "0") == "1"


def resolve_impl(impl: str, seq_len: int, num_heads: int = 0, head_dim: int = 0) -> str:
    """The attention path to run; "auto" picks fused only when given the head
    layout (num_heads, head_dim) and the kernel supports it."""
    if impl not in ("auto", "xla", "splash", "fused"):
        raise ValueError(f"unknown attention {impl!r} (auto, xla, splash, fused)")
    on_tpu = jax.default_backend() == "tpu"
    if impl == "auto":
        if on_tpu and seq_len >= SPLASH_MIN_LEN and seq_len % SPLASH_BLOCK == 0:
            return "splash"
        from . import attention_pallas

        if on_tpu and num_heads and attention_pallas.supported(seq_len, num_heads, head_dim):
            return "fused"
        return "xla"
    if impl in ("splash", "fused") and not on_tpu and not _interpret_off_tpu():
        return "xla"
    return impl


def rope(x: jax.Array, positions: jax.Array, base: float, time_axis: int = 1) -> jax.Array:
    """Rotate pairs (i, i + d/2) of x [B, T, H, d] (time_axis=1; [B, H, T, d] with time_axis=2) by angle
    position * base^(-2i/d).

    x * cos + swap_halves(x) * [-sin, sin], with the halves swapped by a [d, d] permutation matmul (exact) instead
    of slicing x into two d/2-wide halves: on TPU, d = 64 already fills only half of the 128 lanes, and the
    halves (and their gradients) a quarter. v5e, 1024 x 16, seq 1024, splash: the training step at 16 x 1024
    tokens went 314 -> 277 ms."""
    d = x.shape[-1]
    half = d // 2
    inv = base ** (-jnp.arange(half, dtype=jnp.float32) / half)
    ang = positions.astype(jnp.float32)[:, None] * inv[None]  # [T, d/2]
    shape = [1] * x.ndim
    shape[time_axis], shape[-1] = ang.shape[0], d
    cos = jnp.concatenate([jnp.cos(ang)] * 2, -1).reshape(shape)
    sin = jnp.concatenate([-jnp.sin(ang), jnp.sin(ang)], -1).reshape(shape)
    j = jnp.arange(d)
    swap = (j[:, None] == jnp.where(j < half, j + half, j - half)[None, :]).astype(x.dtype)
    swapped = jnp.dot(x, swap, preferred_element_type=jnp.float32)
    return (x.astype(jnp.float32) * cos + swapped * sin).astype(x.dtype)


def causal_mask(q_pos: jax.Array, k_pos: jax.Array, window: int = 0) -> jax.Array:
    """[..., Q, K] true where a query at q_pos may attend to a key at k_pos: earlier or the same position, and
    with window > 0 fewer than `window` positions back."""
    d = q_pos[..., :, None] - k_pos[..., None, :]
    return (d >= 0) & (d < window) if window > 0 else d >= 0


@functools.lru_cache(maxsize=None)
def _splash_kernel(num_heads: int, seq_len: int, interpret: bool, window: int = 0):
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm

    if 0 < window < seq_len:  # the query itself and window - 1 positions back
        one = lambda: sm.LocalMask((seq_len, seq_len), window_size=(window - 1, 0), offset=0)
    else:
        one = lambda: sm.CausalMask((seq_len, seq_len))
    mask = sm.MultiHeadMask([one() for _ in range(num_heads)])
    b = next(t for t in SPLASH_TILES if seq_len % t == 0)
    # the fused backward writes one f32 dq partial per key tile ([T / b, T, d] per head), so its cost grows with T^2 even
    # for local attention: v5e-1, d768 x 12, window 512, 64k tokens/step: 137k tok/s at 2k, 86k at 32k, OOM at 64k;
    # separate dq kernel: flat 135k tok/s up to 128k (experiments/results/longctx_v5e1). MEMPOOL_SPLASH_SEPARATE_DQ_FROM=T
    # opts in from that sequence length on (default 0: always fused, as before)
    sep = 0 < int(os.environ.get("MEMPOOL_SPLASH_SEPARATE_DQ_FROM", "0")) <= seq_len
    tiles = sk.BlockSizes(block_q=b, block_kv=b, block_kv_compute=b, block_q_dkv=b, block_kv_dkv=b,
                          block_kv_dkv_compute=b, use_fused_bwd_kernel=not sep,
                          **(dict(block_q_dq=b, block_kv_dq=b) if sep else {}))
    # the kernel's mask arrays must be concrete: it is cached, and its first
    # use can be inside a trace (e.g. the trainer's jitted init)
    with jax.ensure_compile_time_eval():
        return sk.make_splash_mha(mask, block_sizes=tiles, head_shards=1, q_seq_shards=1, interpret=interpret)


@perfdebug.kernel("splash_causal")
def splash_causal(q: jax.Array, k: jax.Array, v: jax.Array, dp_mesh: str = "", heads_first: bool = False,
                  window: int = 0) -> jax.Array:
    """Causal attention of already-scaled q and k, v [B, T, H, d] -> [B, T, H, d] ([B, H, T, d], the kernel's
    own layout, in and out with heads_first); window > 0: local (causal_mask)."""
    B, T, H, _ = q.shape
    if heads_first:
        H, T = T, H
    if T % SPLASH_BLOCK:
        raise ValueError(f"splash attention needs the sequence length to be a multiple of {SPLASH_BLOCK} (got {T})")
    kernel = _splash_kernel(H, T, jax.default_backend() != "tpu", window if 0 < window < T else 0)
    to_bhtd = (lambda a: a) if heads_first else (lambda a: a.transpose(0, 2, 1, 3))

    def per_device(q, k, v):
        return jax.vmap(kernel)(q, k, v)

    q, k, v = to_bhtd(q), to_bhtd(k), to_bhtd(v)
    if dp_mesh:
        from . import sharded_pool

        mesh = sharded_pool.get(dp_mesh)[0]
        # a batch that does not split over the devices (the trainer's
        # one-sequence init) runs whole on each: a Pallas call on arrays
        # spread over the mesh must be inside a shard_map either way
        P = jax.sharding.PartitionSpec
        spec = P(sharded_pool.AXIS) if B % mesh.shape[sharded_pool.AXIS] == 0 else P()
        return to_bhtd(sharded_pool._shard_map(per_device, mesh, (spec, spec, spec), spec)(q, k, v))
    return to_bhtd(per_device(q, k, v))


class _Proj(nn.Module):
    """nn.DenseGeneral's parameters (same names, shapes, initialisation and
    random stream) applied as one flat matrix: kernel in_shape + features,
    input [..., prod(in_shape)] -> output [..., prod(features)]. The fused
    attention path keeps q, k, v and its output as lane-dense [B, T, H * d]
    arrays this way; [B, T, H, d] with d = 64 is padded to 128 lanes on TPU,
    and every reshape between the two is a copy."""
    in_shape: tuple
    features: tuple
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        n_in, n_out = math.prod(self.in_shape), math.prod(self.features)
        init = nn.initializers.lecun_normal()
        kernel = self.param("kernel", lambda rng, shape, dtype: init(rng, (n_in, n_out), dtype).reshape(shape),
                            self.in_shape + self.features, jnp.float32)
        bias = self.param("bias", lambda rng, shape, dtype: jnp.zeros(shape, dtype), self.features, jnp.float32)
        x, kernel, bias = x.astype(self.dtype), kernel.astype(self.dtype), bias.astype(self.dtype)
        return jax.lax.dot_general(x, kernel.reshape(n_in, n_out), (((x.ndim - 1,), (0,)), ((), ()))) + \
            bias.reshape(n_out)


class _HeadProj(nn.Module):
    """nn.DenseGeneral(features=(H, d)) on [B, T, D] (same parameter names, shapes, initialisation and random
    stream) with the output laid out [B, H, T, d], splash's layout: XLA writes the matmul result that way, so
    neither pass needs a [B, T, H, d] <-> [B, H, T, d] transpose (with d = 64 padded to 128 lanes, each of those
    copies cost ~0.5 ms per tensor and layer in the backward at 16 x 1024 tokens on v5e)."""
    heads: int
    head_dim: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        D, H, d = x.shape[-1], self.heads, self.head_dim
        init = nn.initializers.lecun_normal()
        kernel = self.param("kernel", lambda rng, shape, dtype: init(rng, (D, H * d), dtype).reshape(shape),
                            (D, H, d), jnp.float32)
        bias = self.param("bias", lambda rng, shape, dtype: jnp.zeros(shape, dtype), (H, d), jnp.float32)
        x, kernel, bias = x.astype(self.dtype), kernel.astype(self.dtype), bias.astype(self.dtype)
        return jnp.einsum("btd,dhe->bhte", x, kernel) + bias[None, :, None, :]


class _HeadOut(nn.Module):
    """nn.DenseGeneral(features=D, axis=(-2, -1)) (same parameters) reading its input as [B, H, T, d]."""
    features: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, o: jax.Array) -> jax.Array:
        H, d, D = o.shape[1], o.shape[3], self.features
        init = nn.initializers.lecun_normal()
        kernel = self.param("kernel", lambda rng, shape, dtype: init(rng, (H * d, D), dtype).reshape(shape),
                            (H, d, D), jnp.float32)
        bias = self.param("bias", lambda rng, shape, dtype: jnp.zeros(shape, dtype), (D,), jnp.float32)
        o, kernel, bias = o.astype(self.dtype), kernel.astype(self.dtype), bias.astype(self.dtype)
        return jnp.einsum("bhte,hed->btd", o, kernel) + bias


class CausalSelfAttention(nn.Module):
    num_heads: int
    dtype: Any = jnp.float32
    fp32_softmax: bool = True
    dropout_rate: float = 0.0
    deterministic: bool = True
    decode: bool = False
    impl: str = "auto"
    rope_base: float = 0.0
    dp_mesh: str = ""
    window: int = 0  # >0: local attention over the last `window` positions

    @nn.compact
    def __call__(self, x: jax.Array, positions: jax.Array | None = None) -> jax.Array:
        B, T, D = x.shape
        H = self.num_heads
        if D % H:
            raise ValueError(f"d_model {D} is not divisible by {H} heads")
        d = D // H
        local = 0 < self.window < T
        if not self.decode and not self.rope_base and not local and resolve_impl(self.impl, T, H, d) == "fused":
            return self._fused(x, H, d)
        if not self.decode and resolve_impl(self.impl, T, H, d) == "splash":
            return self._splash(x, H, d, positions)
        dense = functools.partial(nn.DenseGeneral, axis=-1, dtype=self.dtype, features=(H, d))
        q, k, v = dense(name="query")(x), dense(name="key")(x), dense(name="value")(x)
        if self.rope_base:
            pos = positions if positions is not None else jnp.arange(T)
            q, k = rope(q, pos, self.rope_base), rope(k, pos, self.rope_base)

        if self.decode:
            k, v, mask = self._cached(q, k, v)
            out = self._xla(q, k, v, mask)
        elif (impl := resolve_impl(self.impl, T, H, d)) in ("splash", "fused") and not (local and impl == "fused"):
            if self.dropout_rate > 0 and not self.deterministic:
                raise NotImplementedError(f"attention dropout with {impl} attention")
            if impl == "splash":
                out = splash_causal(self._scale(q), k, v, self.dp_mesh, window=self.window)
            else:
                from . import attention_pallas

                if not attention_pallas.supported(T, H, D // H):
                    raise ValueError(f"fused attention does not support T={T}, {H} heads of {D // H}")
                # with rope: q and k are rotated per head, so the [B, T, H, d] entry point
                out = attention_pallas.causal_attention(self._scale(q), k, v, self.dp_mesh,
                                                        interpret=jax.default_backend() != "tpu")
        else:
            pos = jnp.arange(T)
            out = self._xla(q, k, v, causal_mask(pos, pos, self.window)[None, None])
        return nn.DenseGeneral(features=D, axis=(-2, -1), dtype=self.dtype, name="out")(out)

    def _splash(self, x, H, d, positions):
        """Splash attention with q, k, v projected straight into its [B, H, T, d] layout."""
        if self.dropout_rate > 0 and not self.deterministic:
            raise NotImplementedError("attention dropout with splash attention")
        T = x.shape[1]
        proj = lambda name: _HeadProj(H, d, self.dtype, name=name)(x)
        q, k, v = proj("query"), proj("key"), proj("value")
        if self.rope_base:
            pos = positions if positions is not None else jnp.arange(T)
            q, k = rope(q, pos, self.rope_base, time_axis=2), rope(k, pos, self.rope_base, time_axis=2)
        out = splash_causal(self._scale(q), k, v, self.dp_mesh, heads_first=True, window=self.window)
        return _HeadOut(x.shape[-1], self.dtype, name="out")(out)

    def _fused(self, x, H, d):
        """attention_pallas on flat [B, T, H * d] projections (same parameters as the other paths)."""
        from . import attention_pallas

        B, T, D = x.shape
        if not attention_pallas.supported(T, H, d):
            raise ValueError(f"fused attention does not support T={T}, {H} heads of {d}")
        if self.dropout_rate > 0 and not self.deterministic:
            raise NotImplementedError("attention dropout with fused attention")
        proj = lambda name: _Proj((D,), (H, d), self.dtype, name=name)(x)
        q, k, v = proj("query"), proj("key"), proj("value")
        q = q / jnp.sqrt(d).astype(self.dtype)
        out = attention_pallas.causal_attention_flat(q, k, v, d, self.dp_mesh,
                                                     interpret=jax.default_backend() != "tpu")
        return _Proj((H, d), (D,), self.dtype, name="out")(out)

    def _cached(self, q, k, v):
        """Flax's decode cache. Initialising (no cache yet, a full-length
        input): create zero caches of k/v's shape, attend causally. Then n
        tokens per call (one when generating; a whole prompt at once to fill
        the cache): write their keys/values from cache_index on, each token
        attending to the positions cached before it and itself. Returns
        (keys, values, mask)."""
        is_initialized = self.has_variable("cache", "cached_key")
        ck = self.variable("cache", "cached_key", jnp.zeros, k.shape, k.dtype)
        cv = self.variable("cache", "cached_value", jnp.zeros, v.shape, v.dtype)
        ci = self.variable("cache", "cache_index", lambda: jnp.array(0, dtype=jnp.int32))
        if not is_initialized:
            pos = jnp.arange(q.shape[1])
            return k, v, causal_mask(pos, pos, self.window)[None, None]
        B, L, H, d = ck.value.shape
        n = q.shape[1]
        if q.shape != (B, n, H, d) or n > L:
            raise ValueError(f"decode query {q.shape} does not fit the cache {ck.value.shape}")
        cur = ci.value
        zero = jnp.array(0, dtype=cur.dtype)
        ck.value = jax.lax.dynamic_update_slice(ck.value, k, (zero, cur, zero, zero))
        cv.value = jax.lax.dynamic_update_slice(cv.value, v, (zero, cur, zero, zero))
        ci.value = cur + n
        mask = causal_mask(cur + jnp.arange(n), jnp.arange(L), self.window)
        return ck.value, cv.value, jnp.broadcast_to(mask, (B, 1, n, L))

    def _scale(self, q):
        return q / jnp.sqrt(q.shape[-1]).astype(self.dtype)

    def _xla(self, q, k, v, mask):
        """Flax's dot_product_attention, step for step."""
        w = jnp.einsum("...qhd,...khd->...hqk", self._scale(q), k)
        w = jnp.where(mask, w, jnp.finfo(self.dtype).min)
        if self.fp32_softmax and jnp.dtype(self.dtype) != jnp.float32:
            w = jax.nn.softmax(w.astype(jnp.float32))
        else:
            w = jax.nn.softmax(w).astype(self.dtype)
        if self.dropout_rate > 0 and not self.deterministic:
            keep = 1.0 - self.dropout_rate
            m = jax.random.bernoulli(self.make_rng("dropout"), keep, (1,) * (k.ndim - 2) + w.shape[-2:])
            w = w * (m.astype(self.dtype) / jnp.asarray(keep, dtype=self.dtype))
        return jnp.einsum("...hqk,...khd->...qhd", w, v)
