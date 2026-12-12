"""Small transformer backbone that reads knowledge from a shared memory pool."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn
from jax.ad_checkpoint import checkpoint_name

from .attention import CausalSelfAttention
from .config import ModelConfig
from .compressed_attention import CompressedAttention
from .latent_attention import LatentAttention, layer_plan
from .memory import MemoryPool
from .moe import MoEFeedForward
from .slab_pool import SlabTable


class _DenseKernel(nn.Module):
    """An nn.Dense's kernel parameter alone ([d_in, n_out], same name, init and dtype), for kernels that do the
    matmul themselves."""

    n_out: int

    @nn.compact
    def __call__(self, d_in: int) -> jax.Array:
        return self.param("kernel", nn.initializers.lecun_normal(), (d_in, self.n_out), jnp.float32)


def _fused_slab_router(slabs: int, k: int, d: int) -> bool:
    from . import slab_router_pallas

    return slab_router_pallas.enabled() and slab_router_pallas.supported(slabs, k, d)


class MemoryPoolLM(nn.Module):
    """Causal LM: small backbone + router + one trainable memory pool.

    In each layer listed in `cfg.memory_layers`, a per-layer router projects
    the hidden state into queries, the pool returns the top-k knowledge
    vectors, and a gated projection writes them back into the residual
    stream. All memory layers share the same pool.
    """

    cfg: ModelConfig
    # Autoregressive decoding with a KV cache (one token per call).
    decode: bool = False

    @nn.compact
    def __call__(
        self,
        tokens: jax.Array,
        *,
        train: bool = False,
        pool_off: bool = False,
        route_through_pool: bool = False,
        sparse_grad: bool = False,
        probes: Dict[int, jax.Array] | None = None,
        positions: jax.Array | None = None,
        noise_scale: jax.Array | float = 1.0,
        shuffle_pool: bool = False,
        input_vectors: jax.Array | None = None,
        input_mask: jax.Array | None = None,
        return_hidden: bool = False,
        return_logits: bool = True,
    ) -> Tuple[jax.Array, Dict[str, Any]]:
        """
        pool_off: skip the memory read (the backbone answers alone).
        route_through_pool: in memory layers, block gradients through the
          residual/FFN path, so the loss can reach earlier backbone weights
          only through the router -> pool read. The backbone can still learn
          how to query the pool, but not store answers itself.
        sparse_grad / probes: used by the trainer's sparse pool update. The
          value table is read without gradient, and a zero probe is added to
          each layer's pool read so d(loss)/d(read) can be recovered.
        noise_scale: multiplier on the routing noise (annealed by the trainer).
        shuffle_pool: ablation; each read fetches another slot's vector. If
          the knowledge is in the pool this should break the answers.
        input_vectors / input_mask: [B, T, d_model] vectors used as the input
          wherever the [B, T] mask is true, in place of the token embedding
          (continuous "thoughts" fed back as inputs).
        return_hidden: also return the final hidden states (after the last
          LayerNorm, the vectors the logits are read from) as aux["hidden"],
          and the residual stream after each layer as aux["layers"].
        return_logits: False skips the output projection: logits are None
          and aux["hidden"] holds the final hidden states (the trainer's
          fused cross-entropy reads the tied embedding itself).
        """
        cfg = self.cfg
        B, T = tokens.shape
        # Mixed precision: matmuls run in cfg.compute_dtype, parameters, the
        # residual stream, layer norms, routing and the pool stay float32.
        cdt = jnp.dtype(cfg.compute_dtype)
        f32 = jnp.float32
        embed = nn.Embed(cfg.vocab_size, cfg.d_model, name="embed", dtype=cdt)
        with jax.named_scope("embed"):
            x = embed(tokens).astype(f32)
            if input_vectors is not None:
                x = jnp.where(input_mask[..., None], input_vectors.astype(f32), x)
            if cfg.pos_encoding == "learned":
                pos = self.param(
                    "pos_embed", nn.initializers.normal(0.02), (cfg.max_len, cfg.d_model)
                )
                x = x + (pos[None, :T] if positions is None else pos[positions][None])
            elif cfg.pos_encoding != "rope":
                raise ValueError(f"unknown pos_encoding {cfg.pos_encoding!r} (learned, rope)")

        pool = None
        if cfg.use_memory:
            pool = MemoryPool(
                n_sub_keys=cfg.n_sub_keys,
                heads=cfg.pool_heads,
                d_key=cfg.d_key,
                d_value=cfg.d_value,
                top_k=cfg.top_k,
                routing_noise=cfg.routing_noise,
                init_temperature=cfg.init_temperature,
                min_temperature=cfg.min_temperature,
                balance_temperature_grad=cfg.balance_temperature_grad,
                max_temperature=cfg.max_temperature,
                query_scale=cfg.router_query_scale,
                host_pool=cfg.host_pool,
                value_init_scale=cfg.value_init_scale,
                balance_on_clean_picks=cfg.balance_on_clean_picks,
                pool_mesh=cfg.pool_mesh,
                dp_mesh=cfg.dp_mesh,
                head_concat=cfg.pool_head_concat,
                peer_dim=cfg.pool_peer_dim,
                read_block=cfg.pool_read_block,
                read_dtype=cfg.pool_read_dtype,
                read_dropout=cfg.pool_read_dropout,
                name="pool",
            )

        layer_aux: List[Dict[str, Any]] = []
        moe_balance: List[jax.Array] = []
        slab_stats: List[Tuple[jax.Array, jax.Array, jax.Array, str]] = []
        slab_tables: Dict[int, Tuple[str, SlabTable]] = {}
        if cfg.slab_slabs:
            n_slabs = cfg.slab_slabs // len(cfg.memory_layers) if cfg.slab_per_layer else cfg.slab_slabs
            make = lambda name: (name, SlabTable(n_slabs, cfg.slab_rows, cfg.d_key, cfg.d_value, cfg.slab_capacity,
                                                 cfg.slab_approx_top_k, cfg.slab_dropless, cfg.slab_balance_bias,
                                                 jnp.dtype(cfg.slab_param_dtype), dtype=cdt, mesh=cfg.slab_mesh,
                                                 dp_mesh=cfg.dp_mesh, balance_loss=cfg.slab_balance_loss,
                                                 name=name))
            shared = None if cfg.slab_per_layer else make("slab")
            slab_tables = {i: make(f"slab_table_{i}") if cfg.slab_per_layer else shared for i in cfg.memory_layers}
        if cfg.attn_kind not in ("mha", "latent", "compressed"):
            raise ValueError(f"unknown attn_kind {cfg.attn_kind!r} (mha, latent, compressed)")
        if cfg.kv_share > 1 and cfg.attn_kind == "mha":
            raise ValueError("kv_share > 1 needs attn_kind latent or compressed")
        idx_kls: List[jax.Array] = []
        # per layer: local window (0: global) and the layer whose latent it reads
        plan = layer_plan(cfg.n_layers, cfg.attn_window, cfg.global_every, cfg.kv_share)
        latents: Dict[int, Any] = {}
        residuals: List[jax.Array] = []
        # one reduced-precision copy of the table per training step, shared by the memory layers
        table = pool.read_table() if pool is not None and train and sparse_grad and not pool_off else None
        for i in range(cfg.n_layers):
            h = nn.LayerNorm(name=f"ln_attn_{i}")(x)
            window, source = plan[i]
            rope_base = cfg.rope_base if cfg.pos_encoding == "rope" else 0.0
            with jax.named_scope("attention"):
                if cfg.attn_kind == "compressed":
                    src = i - i % max(cfg.kv_share, 1)  # the group's producer
                    h, ents, kl = CompressedAttention(
                        num_heads=cfg.n_heads, latent=cfg.kv_latent, rope_dim=cfg.kv_rope_dim, compress=cfg.kv_compress,
                        swa=cfg.kv_swa, owner=src == i, fp4=cfg.kv_fp4, fp8_window=cfg.kv_fp8_window,
                        topk=cfg.idx_topk, idx_dim=cfg.idx_dim, dtype=cdt, rope_base=rope_base, decode=self.decode,
                        head_proj=cfg.kv_head_proj, qk_norm=cfg.kv_qk_norm, impl=cfg.attention, dp_mesh=cfg.dp_mesh,
                        name=f"attn_{i}",
                    )(h, positions, latents.get(src))
                    if src == i:
                        latents[i] = ents
                    if cfg.idx_topk:
                        idx_kls.append(kl)
                elif cfg.attn_kind == "latent":
                    h, latent = LatentAttention(
                        num_heads=cfg.n_heads, latent=cfg.kv_latent, rope_dim=cfg.kv_rope_dim, owner=source == i,
                        window=window, dtype=cdt, fp32_softmax=cfg.attn_fp32_softmax, decode=self.decode,
                        impl=cfg.attention, rope_base=rope_base, dp_mesh=cfg.dp_mesh, name=f"attn_{i}",
                    )(h, positions, latents.get(source))
                    if source == i:
                        latents[i] = latent
                else:
                    h = CausalSelfAttention(
                        num_heads=cfg.n_heads,
                        dropout_rate=cfg.dropout,
                        deterministic=not train,
                        decode=self.decode,
                        dtype=cdt,
                        fp32_softmax=cfg.attn_fp32_softmax,
                        impl=cfg.attention,
                        rope_base=rope_base,
                        dp_mesh=cfg.dp_mesh,
                        window=window,
                        name=f"attn_{i}",
                    )(h, positions)
            x = x + h.astype(f32)

            h = nn.LayerNorm(name=f"ln_ffn_{i}")(x)
            is_mem_layer = pool is not None and i in cfg.memory_layers
            y = jnp.zeros_like(x)
            is_moe_layer = cfg.moe_experts and (not cfg.moe_layers or i in cfg.moe_layers)
            with jax.named_scope("ffn"):
                if (not is_mem_layer or cfg.memory_ffn) and is_moe_layer:
                    d_ff = cfg.moe_d_ff or cfg.d_model * cfg.ffn_mult // cfg.moe_top_k
                    y, lb = MoEFeedForward(cfg.moe_experts, d_ff, cfg.moe_top_k, dtype=cdt, name=f"moe_{i}")(h)
                    moe_balance.append(lb)
                elif not is_mem_layer or cfg.memory_ffn:
                    y = nn.Dense(cfg.d_model * cfg.ffn_mult, name=f"ffn_in_{i}", dtype=cdt)(h)
                    y = nn.Dense(cfg.d_model, name=f"ffn_out_{i}", dtype=cdt)(nn.gelu(y)).astype(f32)

            if i in slab_tables and not pool_off:
                with jax.named_scope("slab"):
                    tname, slab = slab_tables[i]
                    q_slab = nn.Dense(cfg.d_key, name=f"slab_query_{i}", dtype=cdt)(h)
                    h2 = h.reshape(-1, h.shape[-1]).astype(f32)
                    if _fused_slab_router(slab.slabs, cfg.slab_top_k, h.shape[-1]):
                        # same parameter as the Dense below (slab_router_i/kernel); the logits stay in VMEM
                        w = _DenseKernel(slab.slabs, name=f"slab_router_{i}")(h.shape[-1])
                        read, lb, dropped, counts = slab(None, q_slab.reshape(-1, cfg.d_key), cfg.slab_top_k,
                                                         router=(h2, w))
                    else:
                        with jax.named_scope("router"):
                            logits = nn.Dense(slab.slabs, use_bias=False, name=f"slab_router_{i}")(h2)
                        read, lb, dropped, counts = slab(logits, q_slab.reshape(-1, cfg.d_key), cfg.slab_top_k)
                    read = read.reshape(*h.shape[:-1], cfg.d_value)
                    gate = nn.silu(nn.Dense(cfg.d_value, name=f"mem_gate_{i}", dtype=cdt)(h))
                    y = y + nn.Dense(cfg.d_model, name=f"mem_out_{i}", dtype=cdt)(read * gate).astype(f32)
                    slab_stats.append((lb, dropped, counts, tname))

            if is_mem_layer:
                if route_through_pool:
                    x, y = jax.lax.stop_gradient(x), jax.lax.stop_gradient(y)
                if not pool_off:
                    # Router: hidden state -> one query per pool head.
                    # routing stays float32: top-k picks must not depend on rounding
                    with jax.named_scope("router"):
                        q = nn.Dense(cfg.pool_heads * cfg.d_key, name=f"router_{i}")(h)
                        q = q.reshape(B, T, cfg.pool_heads, cfg.d_key)
                    row_probe = probes[i] if probes is not None and cfg.pool_peer_dim else None
                    with jax.named_scope("pool"):  # the product-key routing (top-k) and the row read
                        mem, aux = pool(q, train=train, sparse_grad=sparse_grad, noise_scale=noise_scale,
                                        shuffle_reads=shuffle_pool, table=table, row_probe=row_probe)
                    if probes is not None and not cfg.pool_peer_dim:
                        mem = mem + probes[i].reshape(mem.shape)  # [B, T, H, D] probes when heads are apart
                    mem = checkpoint_name(mem, "pool_read")  # kept by TrainConfig.remat (no re-read of the pool)
                    # the gate must not be a path around the pool either
                    h_gate = jax.lax.stop_gradient(h) if route_through_pool else h
                    gate = nn.silu(nn.Dense(mem.shape[-1], name=f"mem_gate_{i}", dtype=cdt)(h_gate))
                    y = y + nn.Dense(cfg.d_model, name=f"mem_out_{i}", dtype=cdt)(mem * gate).astype(f32)
                    layer_aux.append(aux)

            y = nn.Dropout(cfg.dropout, deterministic=not train)(y)
            x = checkpoint_name(x + y, "resid")  # what TrainConfig.remat keeps per layer
            residuals.append(x)

        x = nn.LayerNorm(name="ln_final")(x)
        with jax.named_scope("ce"):  # the tied output projection (the fused CE kernel is in train._loss)
            logits = embed.attend(x.astype(cdt)).astype(f32) if return_logits else None
        aux = merge_layer_aux(layer_aux)
        if moe_balance:
            aux["moe_balance_loss"] = jnp.mean(jnp.stack(moe_balance))
        if idx_kls:
            aux["idx_kl"] = jnp.mean(jnp.stack(idx_kls))
        if slab_stats:
            aux["slab_balance_loss"] = jnp.mean(jnp.stack([s[0] for s in slab_stats]))
            aux["slab_dropped"] = jnp.mean(jnp.stack([s[1] for s in slab_stats]))
            # picks per slab of each table, by parameter name (a shared table sums its layers)
            counts: Dict[str, jax.Array] = {}
            for s in slab_stats:
                counts[s[3]] = counts.get(s[3], 0) + s[2]
            aux["slab_counts"] = counts
        if not return_logits:
            aux["hidden"] = x
        if return_hidden:
            aux["hidden"], aux["layers"] = x, residuals
        return logits, aux


def merge_layer_aux(layer_aux: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not layer_aux:
        return {}
    return {
        "balance_loss": jnp.mean(jnp.stack([a["balance_loss"] for a in layer_aux])),
        "subkey_counts": sum(a["subkey_counts"] for a in layer_aux),
        # None when the pool skipped per-slot counting (TPU training)
        "slot_counts": None if any(a["slot_counts"] is None for a in layer_aux)
        else sum(a["slot_counts"] for a in layer_aux),
        # kept per layer: concatenating along the (batch-sharded) leading
        # axis forces an all-to-all under data parallelism
        "queries": [a["queries"] for a in layer_aux],
        "slots": [a["slots"] for a in layer_aux],
        "weights": [a["weights"] for a in layer_aux],
        "temperature": layer_aux[0]["temperature"],
        # mean weight of the strongest of the top-k vectors (1/k = uniform mix)
        "top1_weight": jnp.mean(jnp.stack([a["top1_weight"] for a in layer_aux])),
        # noisy training sub-key picks that the clean router also makes (1 = noise off)
        "pick_agreement": jnp.mean(jnp.stack([a["pick_agreement"] for a in layer_aux])),
        "shard_dropped": sum(a["shard_dropped"] for a in layer_aux),
    }
