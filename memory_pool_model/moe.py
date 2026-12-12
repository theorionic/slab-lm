"""Mixture-of-experts feed-forward block (ModelConfig.moe_experts): the baseline the memory pool is compared with.

Each token goes to its top-k experts (softmax router, weights renormalised over the k picks). The assignments are
sorted by expert and run as two grouped matmuls (jax.lax.ragged_dot), so no expert computes tokens it was not given
and no token is dropped (no capacity limit). Load balance: the Switch Transformer loss E * sum_e f_e * P_e, with f_e
the share of assignments to expert e and P_e its mean router probability (1.0 when balanced).
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn


class MoEFeedForward(nn.Module):
    experts: int
    d_ff: int  # hidden width of each expert
    top_k: int = 2
    dtype: jnp.dtype = jnp.float32  # compute dtype of the expert matmuls

    @nn.compact
    def __call__(self, h: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """h [..., D] -> (y [..., D] float32, balance loss)."""
        D, E, K, F = h.shape[-1], self.experts, self.top_k, self.d_ff
        x = h.reshape(-1, D)
        n = x.shape[0]

        # routing stays float32, like the pool's
        probs = jax.nn.softmax(nn.Dense(E, use_bias=False, name="router")(x.astype(jnp.float32)), -1)
        w, ids = jax.lax.top_k(probs, K)  # [n, K]
        w = w / w.sum(-1, keepdims=True)
        flat = ids.reshape(-1)
        counts = jnp.zeros((E,), jnp.float32).at[flat].add(1.0)
        balance = E * jnp.sum(counts / (n * K) * probs.mean(0))

        init = nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,))
        w1 = self.param("w1", init, (E, D, F))
        w2 = self.param("w2", init, (E, F, D))
        order = jnp.argsort(flat)  # assignments grouped by expert
        tok = order // K
        sizes = counts.astype(jnp.int32)
        hid = nn.gelu(jax.lax.ragged_dot(x[tok].astype(self.dtype), w1.astype(self.dtype), sizes))
        out = jax.lax.ragged_dot(hid, w2.astype(self.dtype), sizes).astype(jnp.float32)
        out = out * w.reshape(-1)[order][:, None]
        y = jnp.zeros((n, D), jnp.float32).at[tok].add(out)
        return y.reshape(h.shape), balance
