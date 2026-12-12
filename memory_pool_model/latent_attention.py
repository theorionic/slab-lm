"""Latent attention: a key/value cache of a few hundred values per token, for long context.

DeepSeek's multi-head latent attention (MLA, DeepSeek-V2), with two more ways to shrink the cache:

* latent: a layer projects each token to one small vector c (kv_latent wide, RMS-normalised) and one rotary key
  part k_r (kv_rope_dim) that all heads share. Head h's key is [c W_k^h ; rope(k_r)] and its value c W_v^h; its
  query is [q_c ; rope(q_r)], d_model / n_heads wide like the key (so the splash kernel runs unchanged). The cache
  holds kv_latent + kv_rope_dim values per token and layer, against 2 * d_model for full keys and values.
* sharing (ModelConfig.kv_share): the layers of one kind (local or global) form groups of kv_share in order, and
  every layer of a group reads its first layer's c and k_r (cross-layer attention, Brandon et al. 2024), with its
  own W_k, W_v, query and output projections. Only the first layer's latent is cached.
* local windows (ModelConfig.attn_window, global_every): a local layer attends to the last attn_window tokens,
  so its cache stops growing there; only the global layers' caches grow with the context.

Training runs splash on TPU (with the window as a block-sparse mask: T * window work instead of T^2) and the XLA
path elsewhere. Decoding never expands keys or values: scores are (q_c W_k^T) . c + rope(q_r) . rope(k_r) against
the cached c and k_r, and the output reads the probability-weighted sum of c through W_v (the "absorbed" form; the
same numbers as the expanded one).
"""

from __future__ import annotations

from typing import Any, List, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn

from .attention import causal_mask, resolve_impl, rope, splash_causal


def layer_plan(n_layers: int, window: int = 0, global_every: int = 0, share: int = 1) -> List[Tuple[int, int]]:
    """Per layer (window, source): window 0 for a global layer; source, the layer whose latent it reads (itself
    when it computes one). Layers global_every - 1, 2 * global_every - 1, ... are global, the others local when
    window > 0; each kind is grouped in order into runs of `share` layers."""
    if share < 1:
        raise ValueError(f"kv_share must be at least 1 (got {share})")
    plan, seen, first = [], {}, {}
    for i in range(n_layers):
        w = 0 if window <= 0 or (global_every and (i + 1) % global_every == 0) else window
        n = seen.get(w, 0)
        if n % share == 0:
            first[w] = i
        seen[w] = n + 1
        plan.append((w, first[w]))
    return plan


def cache_values_per_token(cfg, context: int) -> float:
    """The decode cache per token at a given context length, in stored values (keys and values, or latents),
    counting a local layer's cache only up to its window: what grows with the context, plus the windows' share."""
    plan = layer_plan(cfg.n_layers, cfg.attn_window, cfg.global_every,
                      cfg.kv_share if cfg.attn_kind == "latent" else 1)
    per = cfg.kv_latent + cfg.kv_rope_dim if cfg.attn_kind == "latent" else 2 * cfg.d_model
    stored = [w for i, (w, src) in enumerate(plan) if src == i]
    return sum(per * (min(w, context) if w else context) for w in stored) / context


def _param(module: nn.Module, name: str, fan_in: int, shape: Tuple[int, ...]) -> jax.Array:
    """A weight of the given shape, initialised like a [fan_in, rest] Lecun-normal matrix (as Dense)."""
    init = nn.initializers.lecun_normal()
    rest = 1
    for s in shape:
        rest *= s
    return module.param(name, lambda rng: init(rng, (fan_in, rest // fan_in), jnp.float32).reshape(shape))


class LatentAttention(nn.Module):
    """One layer's latent attention. __call__(x [B, T, D], positions, shared) -> (y [B, T, D], latent):
    a layer that computes its latent (owner) returns it for the layers sharing it, which pass it as `shared`."""
    num_heads: int
    latent: int = 256
    rope_dim: int = 64
    owner: bool = True
    window: int = 0
    dtype: Any = jnp.float32
    fp32_softmax: bool = True
    decode: bool = False
    impl: str = "auto"
    rope_base: float = 10000.0
    dp_mesh: str = ""

    @nn.compact
    def __call__(self, x: jax.Array, positions: jax.Array | None = None, shared: tuple | None = None):
        B, T, D = x.shape
        H, C, R = self.num_heads, self.latent, self.rope_dim
        if D % H:
            raise ValueError(f"d_model {D} is not divisible by {H} heads")
        d = D // H
        n = d - R  # the content part of a query or key
        if n <= 0:
            raise ValueError(f"latent attention needs heads wider than kv_rope_dim ({d} <= {R})")
        if not self.rope_base:
            raise ValueError("latent attention needs rotary positions (pos_encoding rope)")
        cdt = self.dtype
        pos = positions if positions is not None else jnp.arange(T)
        xc = x.astype(cdt)

        if self.owner:
            w_down = _param(self, "kv_down", D, (D, C + R))
            ckr = jnp.einsum("btd,de->bte", xc, w_down.astype(cdt))
            c = nn.RMSNorm(dtype=cdt, name="kv_norm")(ckr[..., :C]).astype(cdt)
            kr = rope(ckr[..., C:][:, :, None, :], pos, self.rope_base)[:, :, 0]
            shared = self._cache(c, kr) if self.decode else (c, kr, None)
        elif shared is None:
            raise ValueError("a layer sharing another layer's latent needs it passed as `shared`")
        c, kr, cur = shared

        w_q = _param(self, "query", D, (D, H, d)).astype(cdt)
        w_up = _param(self, "kv_up", C, (C, H, n + d)).astype(cdt)
        w_k, w_v = w_up[..., :n], w_up[..., n:]
        w_o = _param(self, "out", H * d, (H, d, D)).astype(cdt)
        q = jnp.einsum("btd,dhe->bhte", xc, w_q)  # [B, H, T, d]: splash's layout, no transposes
        q_c, q_r = q[..., :n], rope(q[..., n:], pos, self.rope_base, time_axis=2)
        scale = jnp.asarray(d ** -0.5, cdt)

        if cur is None:  # a whole sequence (training, or the decode cache's first call)
            k = jnp.concatenate([jnp.einsum("btc,che->bhte", c, w_k),
                                 jnp.broadcast_to(kr[:, None], (B, H, T, R)).astype(cdt)], -1)
            v = jnp.einsum("btc,che->bhte", c, w_v)
            q = jnp.concatenate([q_c, q_r], -1) * scale
            if not self.decode and resolve_impl(self.impl, T) == "splash":
                out = splash_causal(q, k, v, self.dp_mesh, heads_first=True, window=self.window)
            else:
                mask = causal_mask(pos, pos, self.window)
                s = jnp.einsum("bhqe,bhke->bhqk", q, k)
                out = jnp.einsum("bhqk,bhke->bhqe", self._softmax(s, mask), v)
        else:  # decoding against the cached latents: never expand keys or values
            L = c.shape[1]
            q_lat = jnp.einsum("bhte,che->bhtc", q_c, w_k)
            s = jnp.einsum("bhtc,blc->bhtl", q_lat, c) + jnp.einsum("bhte,ble->bhtl", q_r, kr.astype(cdt))
            mask = causal_mask(cur + jnp.arange(T), jnp.arange(L), self.window)
            ctx = jnp.einsum("bhtl,blc->bhtc", self._softmax(s * scale, mask), c)
            out = jnp.einsum("bhtc,che->bhte", ctx, w_v)
        y = jnp.einsum("bhte,hed->btd", out, w_o)
        return y, (shared if self.owner else None)

    def _softmax(self, s: jax.Array, mask: jax.Array) -> jax.Array:
        dt = s.dtype
        if self.fp32_softmax and jnp.dtype(dt) != jnp.float32:
            s = s.astype(jnp.float32)
        s = jnp.where(mask, s, jnp.finfo(s.dtype).min)
        return jax.nn.softmax(s).astype(dt)

    def _cache(self, c: jax.Array, kr: jax.Array):
        """The decode cache of the latents, like attention.CausalSelfAttention._cached: the first call (a
        full-length input) makes it and attends causally; later calls write their tokens' latents from
        cache_index on. Returns (latents, rotary keys, index of the first new token or None)."""
        is_initialized = self.has_variable("cache", "cached_latent")
        cc = self.variable("cache", "cached_latent", jnp.zeros, c.shape, c.dtype)
        cr = self.variable("cache", "cached_rope", jnp.zeros, kr.shape, kr.dtype)
        ci = self.variable("cache", "cache_index", lambda: jnp.array(0, dtype=jnp.int32))
        if not is_initialized:
            return c, kr, None
        n = c.shape[1]
        if n > cc.value.shape[1] or c.shape[2] != cc.value.shape[2]:
            raise ValueError(f"decode input {c.shape} does not fit the cache {cc.value.shape}")
        cur = ci.value
        zero = jnp.array(0, dtype=cur.dtype)
        cc.value = jax.lax.dynamic_update_slice(cc.value, c, (zero, cur, zero))
        cr.value = jax.lax.dynamic_update_slice(cr.value, kr, (zero, cur, zero))
        ci.value = cur + n
        return cc.value, cr.value, cur
