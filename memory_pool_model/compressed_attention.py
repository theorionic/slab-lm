"""Compressed attention (ModelConfig.attn_kind "compressed"): a global KV cache of a few hundred bytes per token.

After DeepSeek-V4 / V4.1-Flash (arXiv 2606.19348, 2609.19969): CSA2-style compressed entries, cross-layer reuse,
FP4 storage, a short sliding window in every layer, and (optionally) an indexer that picks the top-k entries.

* Producer layers (the first of every kv_share layers) turn every `compress` (m) tokens into one entry: per token a
  value kv = x W_kv and pooling logits z = x W_z (both kv_latent = C wide); an entry is the softmax-over-the-block
  (per channel, plus a learned bias per block position) weighted sum of its m values, RMS-normalised, its last
  kv_rope_dim channels rotated at the block's last position. Training stores it through an FP4 round trip (E2M1
  values, one E4M3 scale per 16 channels, straight-through gradient), as the cache would hold it: C / 2 + C / 16
  bytes. Entry j covers tokens j m .. j m + m - 1 and is visible from token j m + m - 1 on.
* Every layer reads the entries of its group's producer as keys and values at once (multi-query: every head's query
  is C wide), with its own queries and output projection; and its own sliding window: per token a C-wide local
  latent (RMS-normalised, rotated at its position) over the last `swa` tokens (itself included). Global entries,
  window and a sink (a key of logit 0 and value 0) share one softmax.
* idx_topk > 0 (D5): an indexer picks, per query, the top-k visible entries (one choice for all heads): index keys
  idx_dim wide projected from the entries, index queries from the layer's input, both L2-normalised, times a learned
  temperature. Only picked entries (and the window) are attended. The indexer is trained by the KL from the layer's
  head-averaged attention over all visible entries (stop-gradient) to its softmax, like DeepSeek's DSA warm-up; its
  inputs are stop-gradient, so the KL trains the indexer alone (returned for TrainConfig.idx_kl_coef).

Cache per token (cache_bytes_per_token): producers x (C / 2 + C / 16 [+ idx_dim / 2 + idx_dim / 16]) / m bytes of
global entries; the windows are a fixed swa x layers x C bytes (FP8) per sequence, whatever the context.

The XLA path here runs queries in chunks of `swa` (one band of the window each) under jax.checkpoint, so memory is
O(T * T / m) only per chunk; the global part still computes every entry's score (a Pallas kernel that skips
unpicked entries is the speed step after the quality test). Decoding (an incremental cache) is not implemented yet.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import flax.linen as nn

import functools
import os

import numpy as np

from . import perfdebug
from .attention import SPLASH_TILES, resolve_impl, rope
from .latent_attention import _param

_NEG = -1e30  # masked score (finite, so rows with nothing visible stay NaN-free)
_FP4_HALF_STEPS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # midpoints of the E2M1 grid 0, .5, 1, 1.5, 2, 3, 4, 6
_FP4_STEP_UP = (0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0)


def _wide_prep() -> bool:
    """MEMPOOL_D4_PREP=wide: the rotary tail and the per-head keys without 32- / 96- / 224-wide slices and concats
    (those pad to 128 TPU lanes and cost layout copies forward and backward). Same parameters, same results."""
    return os.environ.get("MEMPOOL_D4_PREP", "old") == "wide"


def rope_tail(x: jax.Array, positions: jax.Array, base: float, R: int, time_axis: int = 1) -> jax.Array:
    """attention.rope applied to the last R channels of x [..., d], the first d - R left as they are, with no slice or
    concat of x: full-width cos / sin tables (1 / 0 on the first d - R channels) and one [d, d] permutation matmul.
    Equal to concat([x[..., :d - R], rope(x[..., d - R:])]) bit for bit."""
    d = x.shape[-1]
    n, half = d - R, R // 2
    inv = base ** (-jnp.arange(half, dtype=jnp.float32) / half)
    ang = positions.astype(jnp.float32)[:, None] * inv[None]  # [T, R / 2]
    T = ang.shape[0]
    shape = [1] * x.ndim
    shape[time_axis], shape[-1] = T, d
    cos = jnp.concatenate([jnp.ones((T, n), jnp.float32), jnp.cos(ang), jnp.cos(ang)], -1).reshape(shape)
    sin = jnp.concatenate([jnp.zeros((T, n), jnp.float32), -jnp.sin(ang), jnp.sin(ang)], -1).reshape(shape)
    j = jnp.arange(d)
    partner = jnp.where(j < n, j, jnp.where(j < n + half, j + half, j - half))
    swap = (j[:, None] == partner[None, :]).astype(x.dtype)
    swapped = jnp.dot(x, swap, preferred_element_type=jnp.float32)
    return (x.astype(jnp.float32) * cos + swapped * sin).astype(x.dtype)


def fp4_round_trip(x: jax.Array, block: int = 16) -> jax.Array:
    """x [..., C] -> x as stored in FP4: E2M1 values with one E4M3 scale per `block` channels (max |x| / 6, rounded
    to E4M3), then decoded. Nearest rounding; gradient straight through."""
    shape = x.shape
    xf = x.astype(jnp.float32).reshape(*shape[:-1], shape[-1] // block, block)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    scale = (amax / 6.0).astype(jnp.float8_e4m3fn).astype(jnp.float32)
    scale = jnp.where(scale > 0, scale, 1.0)
    a = jnp.minimum(jnp.abs(xf) / scale, 6.0)
    q = sum(step * (a > t) for t, step in zip(_FP4_HALF_STEPS, _FP4_STEP_UP))
    out = (jnp.sign(xf) * q * scale).reshape(shape).astype(x.dtype)
    return x + jax.lax.stop_gradient(out - x)


def fp8_round_trip(x: jax.Array) -> jax.Array:
    """x [..., C] -> x as stored in FP8 E4M3 with one float32 scale per row (max |x| / 448); gradient straight
    through."""
    xf = x.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-12) / 448.0
    out = ((xf / scale).astype(jnp.float8_e4m3fn).astype(jnp.float32) * scale).astype(x.dtype)
    return x + jax.lax.stop_gradient(out - x)


def cache_bytes_per_token(cfg) -> float:
    """Global KV bytes per token of a compressed-attention model (what grows with the context)."""
    producers = -(-cfg.n_layers // max(cfg.kv_share, 1))
    entry = cfg.kv_latent / 2 + cfg.kv_latent / 16 if cfg.kv_fp4 else 2 * cfg.kv_latent
    idx = (cfg.idx_dim / 2 + cfg.idx_dim / 16 if cfg.kv_fp4 else 2 * cfg.idx_dim) if cfg.idx_topk else 0
    return producers * (entry + idx) / cfg.kv_compress


def window_bytes_per_sequence(cfg) -> float:
    """The sliding windows' fixed cache per sequence (FP8 latents), independent of the context length."""
    return cfg.n_layers * cfg.kv_swa * cfg.kv_latent * (1 if cfg.kv_fp8_window else 2)


class CompressedAttention(nn.Module):
    """One layer. __call__(x [B, T, D], positions [T], shared) -> (y [B, T, D], shared entries (producer) or None,
    indexer KL (a scalar, 0 without an indexer))."""
    num_heads: int
    latent: int = 256
    rope_dim: int = 64
    compress: int = 2
    swa: int = 128
    owner: bool = True
    fp4: bool = True
    fp8_window: bool = True
    topk: int = 0
    idx_dim: int = 64
    dtype: Any = jnp.float32
    rope_base: float = 10000.0
    decode: bool = False
    head_proj: bool = False  # MLA-style per-head key / value projections of the entries (ModelConfig.kv_head_proj)
    qk_norm: bool = False  # head_proj: RMSNorm of each head's query and key (ModelConfig.kv_qk_norm)
    impl: str = "auto"  # "splash" (TPU) runs D4 as one block-sparse splash call; D5 and other backends: _attend
    dp_mesh: str = ""

    @nn.compact
    def __call__(self, x: jax.Array, positions: jax.Array | None = None, shared: tuple | None = None):
        if self.decode:
            raise NotImplementedError("compressed attention has no incremental decode cache yet")
        B, T, D = x.shape
        H, C, R, m, W = self.num_heads, self.latent, self.rope_dim, self.compress, self.swa
        if T % m or T % W:
            raise ValueError(f"sequence length {T} must be a multiple of compress {m} and swa {W}")
        if R > C or R % 2:
            raise ValueError(f"kv_rope_dim {R} must be even and at most kv_latent {C}")
        if not self.rope_base:
            raise ValueError("compressed attention needs rotary positions (pos_encoding rope)")
        cdt = self.dtype
        pos = positions if positions is not None else jnp.arange(T)
        xc = x.astype(cdt)
        N = T // m

        def rot(v, p):  # rotate the last R channels of v [B, L, C] at positions p [L]
            if not R:
                return v
            if _wide_prep():
                return rope_tail(v[:, :, None, :], p, self.rope_base, R)[:, :, 0]
            vr = rope(v[..., C - R:][:, :, None, :], p, self.rope_base)[:, :, 0]
            return jnp.concatenate([v[..., :C - R], vr.astype(v.dtype)], -1)

        if self.owner:
            w_kvz = _param(self, "kv_pool", D, (D, 2 * C)).astype(cdt)
            kvz = jnp.einsum("btd,de->bte", xc, w_kvz)
            kv = kvz[..., :C].reshape(B, N, m, C).astype(jnp.float32)
            z = kvz[..., C:].reshape(B, N, m, C).astype(jnp.float32)
            bias = self.param("pool_bias", nn.initializers.zeros, (m, C))
            wts = jax.nn.softmax(z + bias, axis=2)  # per channel, over the block's m tokens
            ent = jnp.sum(wts * kv, axis=2)
            ent = nn.RMSNorm(dtype=jnp.float32, name="entry_norm")(ent)
            ent = rot(ent, pos.reshape(N, m)[:, -1])
            if self.fp4:
                ent = fp4_round_trip(ent)
            ent = ent.astype(cdt)
            k_idx = None
            if self.topk:
                w_ki = _param(self, "idx_key", C, (C, self.idx_dim))
                k_idx = jnp.einsum("bnc,ci->bni", jax.lax.stop_gradient(ent).astype(jnp.float32), w_ki)
                k_idx = k_idx * jax.lax.rsqrt(jnp.sum(k_idx * k_idx, -1, keepdims=True) + 1e-6)
                if self.fp4:
                    k_idx = fp4_round_trip(k_idx)
            shared = (ent, k_idx)
        elif shared is None:
            raise ValueError("a layer reusing another layer's entries needs them passed as `shared`")
        ent, k_idx = shared

        # this layer's own window latents and queries
        w_loc = _param(self, "local_kv", D, (D, C)).astype(cdt)
        lv = nn.RMSNorm(dtype=jnp.float32, name="local_norm")(jnp.einsum("btd,dc->btc", xc, w_loc))
        lv = rot(lv, pos)
        if self.fp8_window:
            lv = fp8_round_trip(lv)
        lv = lv.astype(cdt)
        q_idx = tau = None
        if self.topk:
            w_qi = _param(self, "idx_query", D, (D, self.idx_dim))
            q_idx = jnp.einsum("btd,di->bti", jax.lax.stop_gradient(x).astype(jnp.float32), w_qi)
            q_idx = q_idx * jax.lax.rsqrt(jnp.sum(q_idx * q_idx, -1, keepdims=True) + 1e-6)
            tau = jnp.exp(self.param("idx_log_temp", nn.initializers.constant(jnp.log(10.0)), ()))
        if self.head_proj:
            y, kl = self._head_proj_attend(xc, pos, ent, lv, q_idx, k_idx, tau)
            return y, (shared if self.owner else None), kl
        w_q = _param(self, "query", D, (D, H, C)).astype(cdt)
        q = jnp.einsum("btd,dhc->bthc", xc, w_q)
        q = nn.RMSNorm(dtype=jnp.float32, name="query_norm")(q)
        if R:
            qr = rope(q[..., C - R:], pos, self.rope_base)
            q = jnp.concatenate([q[..., :C - R], qr], -1)
        q = (q * C ** -0.5).astype(cdt)  # [B, T, H, C]
        sink = jnp.zeros((H,), jnp.float32)  # a fixed sink (logit 0, value 0): the splash path has no per-head one

        if not self.topk and resolve_impl(self.impl, T) == "splash":
            out, kl = _splash_d4(q, ent, lv, m, W, self.dp_mesh), jnp.zeros((), jnp.float32)
        else:
            out, kl = _attend(q, ent, lv, sink, q_idx, k_idx, tau, m=m, W=W, topk=self.topk)
        w_o = _param(self, "out", H * C, (H, C, D)).astype(cdt)
        y = jnp.einsum("bthc,hcd->btd", out.astype(cdt), w_o)
        return y, (shared if self.owner else None), kl

    def _head_proj_attend(self, xc, pos, ent, lv, q_idx=None, k_idx=None, tau=None):
        """kv_head_proj: MLA-style heads over the cached entries and window latents. Head h's key is
        [ent_c W_k^h ; ent_r] (ent_r: the entry's rotated last R channels, shared by the heads) and its value
        ent W_v^h, d_model / heads wide like MHA; decoding can fold W_k into the query and W_v into the output, so
        the cache is still the entries. D4 on TPU: one splash MHA call ([B, H, L, dh] layout); D5 / other backends:
        _attend with per-head keys ([B, L, H, dh]). qk_norm: RMSNorm of each head's query and of its non-rotary key
        part (before the rotation)."""
        B, T, D = xc.shape
        H, C, R = self.num_heads, self.latent, self.rope_dim
        dh = D // H
        n = dh - R
        if n <= 0:
            raise ValueError(f"kv_head_proj needs heads wider than kv_rope_dim ({dh} <= {R})")
        cdt = self.dtype
        splash = not self.topk and resolve_impl(self.impl, T) == "splash"
        lay = "bhle" if splash else "blhe"  # keys / values layout ([B, H, L, dh] for splash)
        w_q = _param(self, "query", D, (D, H, dh)).astype(cdt)
        w_k = _param(self, "key_up", C - R, (C - R, H, n)).astype(cdt)
        w_v = _param(self, "value_up", C, (C, H, dh)).astype(cdt)
        q = jnp.einsum(f"btd,dhe->{lay.replace('l', 't')}", xc, w_q)
        if self.qk_norm:
            q = nn.RMSNorm(dtype=jnp.float32, name="query_norm")(q)
        wide = _wide_prep() and not self.qk_norm
        if R and wide:
            q = rope_tail(q, pos, self.rope_base, R, time_axis=2 if splash else 1)
        elif R:
            q = jnp.concatenate([q[..., :n], rope(q[..., n:], pos, self.rope_base, time_axis=2 if splash else 1)], -1)
        q = (q * dh ** -0.5).astype(cdt)
        k_norm = nn.RMSNorm(dtype=jnp.float32, name="key_norm") if self.qk_norm else None

        if wide and R:
            # one [C, H, dh] key weight: W_k on the first C - R input channels -> the first n outputs, and the
            # identity from the last R input channels to the last R outputs (the rotary part, shared by the heads)
            eye = jnp.broadcast_to(jnp.eye(R, dtype=cdt)[:, None, :], (R, H, R))
            w_kf = jnp.concatenate([jnp.pad(w_k, ((0, R), (0, 0), (0, 0))),
                                    jnp.pad(eye, ((C - R, 0), (0, 0), (0, 0)))], -1)

        def kv(lat):  # [B, L, C] -> keys, values in `lay`
            if wide and R:
                return (jnp.einsum(f"blc,che->{lay}", lat, w_kf).astype(cdt),
                        jnp.einsum(f"blc,che->{lay}", lat, w_v).astype(cdt))
            k = jnp.einsum(f"blc,che->{lay}", lat[..., :C - R], w_k)
            if k_norm is not None:
                k = k_norm(k)
            if R:
                r = lat[:, None, :, C - R:] if splash else lat[:, :, None, C - R:]
                k = jnp.concatenate([k.astype(cdt), jnp.broadcast_to(r, k.shape[:-1] + (R,)).astype(cdt)], -1)
            return k.astype(cdt), jnp.einsum(f"blc,che->{lay}", lat, w_v).astype(cdt)

        ke, ve = kv(ent)
        kw, vw = kv(lv)
        w_o = _param(self, "out", H * dh, (H, dh, D)).astype(cdt)
        if splash:
            out = _splash_d4_mha(q, ke, ve, kw, vw, self.compress, self.swa, self.dp_mesh)  # [B, H, T, dh]
            return jnp.einsum("bhte,hed->btd", out.astype(cdt), w_o), jnp.zeros((), jnp.float32)
        out, kl = _attend(q, ke, kw, jnp.zeros((H,), jnp.float32), q_idx, k_idx, tau, m=self.compress, W=self.swa,
                          topk=self.topk, ve=ve, vw=vw)
        return jnp.einsum("bthe,hed->btd", out.astype(cdt), w_o), kl


def _attend(q, ent, lv, sink, q_idx, k_idx, tau, *, m: int, W: int, topk: int, ve=None, vw=None):
    """q [B, T, H, C] (scaled), ent [B, N, C], lv [B, T, C], sink [H]; q_idx [B, T, I], k_idx [B, N, I] or None ->
    (out [B, T, H, C] float32, indexer KL). Query chunks of W rows; chunk c sees all entries (masked) and the window
    latents of chunks c - 1 and c. Keys = values (ent, lv) by default; per-head (kv_head_proj): ent / lv are the
    keys [B, N, H, dk] / [B, T, H, dk] and ve / vw the values [B, N, H, dv] / [B, T, H, dv] -> out [B, T, H, dv]."""
    B, T, H, _ = q.shape
    N = ent.shape[1]
    ve = ent if ve is None else ve
    vw = lv if vw is None else vw
    hk = "h" if ent.ndim == 4 else ""  # per-head keys / values carry a head axis
    nc = T // W

    def chunks(a):  # [B, T, ...] -> [nc, B, 2W, ...]: chunk c - 1 and c
        prev = jnp.concatenate([jnp.zeros_like(a[:, :W]), a[:, :-W]], 1)
        r = lambda v: v.reshape((B, nc, W) + a.shape[2:])
        return jnp.moveaxis(jnp.concatenate([r(prev), r(a)], 2), 1, 0)

    qs = jnp.moveaxis(q.reshape((B, nc, W) + q.shape[2:]), 1, 0)
    lks, lvs = chunks(lv), chunks(vw)
    qis = q_idx.reshape(B, nc, W, -1).transpose(1, 0, 2, 3) if topk else jnp.zeros((nc,))
    j = jnp.arange(N)

    @jax.checkpoint
    def chunk(args):
        c, qc, lc, lvc, qic = args  # qc [B, W, H, C], lc / lvc [B, 2W, (H,) C]
        t = c * W + jnp.arange(W)  # query positions
        visible = j[None, :] < (t[:, None] + 1) // m  # [W, N]: entry complete by position t
        sg = jnp.einsum(f"bwhc,bn{hk}c->bhwn", qc, ent, preferred_element_type=jnp.float32)
        kl = jnp.zeros((), jnp.float32)
        if topk:
            si = jnp.einsum("bwi,bni->bwn", qic, k_idx.astype(jnp.float32)) * tau
            si = jnp.where(visible[None], si, _NEG)  # finite: a query with no entry yet gives no NaN
            # the TPU's approximate top-k (exact top_k sorts every row: 7x slower at 4k entries); a few picks of
            # near-ties may differ
            kth = jax.lax.approx_max_k(jax.lax.stop_gradient(si), min(topk, N), recall_target=0.95)[0][..., -1:]
            picked = (si >= kth) & visible[None]  # [B, W, N]
            # KL(head-averaged attention over all visible entries || indexer softmax), trained into the indexer only
            sgv = jnp.where(visible[None, None], jax.lax.stop_gradient(sg), _NEG)
            target = jnp.mean(jax.nn.softmax(sgv, -1), axis=1)  # [B, W, N]
            logq = jax.nn.log_softmax(si, -1)
            has = jnp.any(visible, -1)[None]  # queries with at least one entry
            ent_kl = jnp.sum(jnp.where(target > 0, target * (jnp.log(jnp.maximum(target, 1e-30)) - logq), 0.0), -1)
            kl = jnp.sum(jnp.where(has, ent_kl, 0.0)) / jnp.maximum(jnp.sum(has) * 1.0, 1.0)
            gmask = picked[:, None]  # [B, 1, W, N]
        else:
            gmask = visible[None, None]
        sg = jnp.where(gmask, sg, _NEG)
        s_pos = c * W - W + jnp.arange(2 * W)  # window key positions
        lmask = (s_pos[None, :] <= t[:, None]) & (s_pos[None, :] > t[:, None] - W) & (s_pos[None, :] >= 0)
        sl = jnp.einsum(f"bwhc,bs{hk}c->bhws", qc, lc, preferred_element_type=jnp.float32)
        sl = jnp.where(lmask[None, None], sl, _NEG)
        s0 = jnp.broadcast_to(sink.astype(jnp.float32)[None, :, None, None], (B, H, W, 1))
        p = jax.nn.softmax(jnp.concatenate([sg, sl, s0], -1), -1)
        o = (jnp.einsum(f"bhwn,bn{hk}c->bwhc", p[..., :N].astype(ve.dtype), ve, preferred_element_type=jnp.float32)
             + jnp.einsum(f"bhws,bs{hk}c->bwhc", p[..., N:N + 2 * W].astype(lvc.dtype), lvc,
                          preferred_element_type=jnp.float32))
        return o, kl

    outs, kls = jax.lax.map(chunk, (jnp.arange(nc), qs, lks, lvs, qis))
    out = jnp.moveaxis(outs, 0, 1).reshape(B, T, H, ve.shape[-1])
    return out, jnp.mean(kls)


# ---------------------------------------------------------------------------- D4 on the splash kernel
# Keys (= values, one shared head) are [entries (N) | sink | padding (to a tile) | window latents (T)]; the mask is
# static per query position: entries complete by then, the sink, and the last W window latents. Splash skips the
# blocks the mask leaves empty, so the work is ~T N / 2 + T W per head instead of T (N + T).
def _d4_mask(T: int, Np: int, m: int, W: int):
    """splash mask of shape (T, Np + T), Np = N + 1 rounded up to a tile (a _ComputableMask: evaluated per block in
    the kernel; splash needs it hashable)."""
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm

    class D4Mask(sm._ComputableMask):
        def __init__(self):
            N = T // m

            def fn(q, kv):
                ent = (kv < N) & (kv < (q + 1) // m)
                sink = kv == N
                s = kv - Np
                win = (kv >= Np) & (s <= q) & (s > q - W)
                return ent | sink | win

            super().__init__((T, Np + T), fn)
            self.key = (T, Np, m, W)

        def __eq__(self, other):
            return isinstance(other, D4Mask) and other.key == self.key

        def __hash__(self):
            return hash(("d4", self.key))

    return D4Mask()


@functools.lru_cache(maxsize=None)
def _d4_kernel(H: int, T: int, m: int, W: int, interpret: bool):
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm

    b = next(t for t in SPLASH_TILES if T % t == 0)
    Np = -(-(T // m + 1) // b) * b
    mask = sm.MultiHeadMask([_d4_mask(T, Np, m, W) for _ in range(H)])
    tiles = sk.BlockSizes(block_q=b, block_kv=b, block_kv_compute=b, block_q_dkv=b, block_kv_dkv=b,
                          block_kv_dkv_compute=b, use_fused_bwd_kernel=True)
    with jax.ensure_compile_time_eval():
        return sk.make_splash_mqa_single_device(mask, block_sizes=tiles, interpret=interpret), Np


def _splash_d4(q, ent, lv, m: int, W: int, dp_mesh: str = ""):
    """q [B, T, H, C] (scaled), ent [B, N, C], lv [B, T, C] -> [B, T, H, C] float32: _attend (topk 0) on splash."""
    B, T, H, C = q.shape
    kernel, Np = _d4_kernel(H, T, m, W, jax.default_backend() != "tpu")
    N = ent.shape[1]

    def per_device(q, ent, lv):
        kv = jnp.concatenate([ent, jnp.zeros((ent.shape[0], Np - N, C), ent.dtype), lv.astype(ent.dtype)], 1)
        o = jax.vmap(kernel)(q.transpose(0, 2, 1, 3), kv, kv)  # MQA: q [H, T, C], k = v [Np + T, C]
        return o.transpose(0, 2, 1, 3)

    if dp_mesh:
        from . import sharded_pool

        mesh = sharded_pool.get(dp_mesh)[0]
        P = jax.sharding.PartitionSpec
        spec = P(sharded_pool.AXIS) if B % mesh.shape[sharded_pool.AXIS] == 0 else P()
        return sharded_pool._shard_map(per_device, mesh, (spec, spec, spec), spec)(q, ent, lv).astype(jnp.float32)
    return per_device(q, ent, lv).astype(jnp.float32)


@functools.lru_cache(maxsize=None)
def _d4_mha_kernel(H: int, T: int, m: int, W: int, interpret: bool):
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm

    b = next(t for t in SPLASH_TILES if T % t == 0)
    Np = -(-(T // m + 1) // b) * b
    mask = sm.MultiHeadMask([_d4_mask(T, Np, m, W) for _ in range(H)])
    # query tiles twice the key tiles (forward and fused backward): the kernel is bound by its per-block cost here,
    # not by the extra masked work of a taller block. v6e, B 2 x H 16 x T 4096 x dh 128 (main run 2026-11): fwd + bwd
    # 4.81 -> 4.23 ms per layer, bit-identical outputs and gradients (1024 / 1024 and 2048-row tiles are slower).
    # MEMPOOL_D4_BLOCK_Q overrides the query tile.
    bq = int(os.environ.get("MEMPOOL_D4_BLOCK_Q", 2 * b))
    if T % bq:
        bq = b
    tiles = sk.BlockSizes(block_q=bq, block_kv=b, block_kv_compute=b, block_q_dkv=bq, block_kv_dkv=b,
                          block_kv_dkv_compute=b, use_fused_bwd_kernel=True)
    with jax.ensure_compile_time_eval():
        return sk.make_splash_mha_single_device(mask, block_sizes=tiles, interpret=interpret), Np


@perfdebug.kernel("splash_d4_mha")
def _splash_d4_mha(q, ke, ve, kw, vw, m: int, W: int, dp_mesh: str = ""):
    """Per-head keys / values: q [B, H, T, dh] (scaled), entries' ke / ve [B, H, N, dh], window kw / vw [B, H, T, dh]
    -> [B, H, T, dh], with the D4 mask (entries | sink | pad | window)."""
    B, H, T, dh = q.shape
    N = ke.shape[2]
    # MEMPOOL_D4_KERNEL=split: entries and window as two kernels merged exactly (d4_kernels.py; same parameters and
    # results up to float rounding). Default "old": the one splash call below.
    split = False
    if os.environ.get("MEMPOOL_D4_KERNEL", "old") == "split":
        from .d4_kernels import split_d4_mha, supported

        split = supported(T, W)
    if not split:
        kernel, Np = _d4_mha_kernel(H, T, m, W, jax.default_backend() != "tpu")

    def per_device(q, ke, ve, kw, vw):
        if split:
            return split_d4_mha(q, ke, ve, kw, vw, m, W)
        pad = jnp.zeros(ke.shape[:2] + (Np - N, dh), ke.dtype)
        k = jnp.concatenate([ke, pad, kw.astype(ke.dtype)], 2)
        v = jnp.concatenate([ve, pad, vw.astype(ve.dtype)], 2)
        return jax.vmap(kernel)(q, k, v)

    if dp_mesh:
        from . import sharded_pool

        mesh = sharded_pool.get(dp_mesh)[0]
        P = jax.sharding.PartitionSpec
        spec = P(sharded_pool.AXIS) if B % mesh.shape[sharded_pool.AXIS] == 0 else P()
        return sharded_pool._shard_map(per_device, mesh, (spec,) * 5, spec)(q, ke, ve, kw, vw)
    return per_device(q, ke, ve, kw, vw)
