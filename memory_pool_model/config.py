"""Configuration dataclasses for the memory-pool language model."""

from __future__ import annotations

import dataclasses
from typing import Tuple


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    # ---- backbone (kept deliberately small: it learns *how* to answer) ----
    vocab_size: int = 256
    max_len: int = 128
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    ffn_mult: int = 1
    dropout: float = 0.0
    # >0: every feed-forward block is a mixture of this many experts (memory_pool_model/moe.py), each token routed
    # to moe_top_k of them; each expert is moe_d_ff wide (0: d_model * ffn_mult / moe_top_k, the dense FFN's
    # compute per token)
    moe_experts: int = 0
    moe_top_k: int = 2
    moe_d_ff: int = 0
    # with moe_experts: the layers whose FFN is the mixture (empty: every layer); the others keep a dense FFN
    moe_layers: Tuple[int, ...] = ()
    # >0: a slab pool (memory_pool_model/slab_pool.py) of this many slabs x slab_rows rows (keys d_key, values
    # d_value), read at memory_layers with dense matmuls only: a token picks slab_top_k slabs and attends over every
    # row of each. For use_memory=False (the FFN stays in those layers, like memory_ffn).
    slab_slabs: int = 0
    slab_rows: int = 2048
    slab_top_k: int = 2
    slab_capacity: float = 1.25
    # one table per memory layer (slab_slabs / len(memory_layers) slabs each, same total size) instead of one shared
    # table: no sum of the layers' whole-table gradients (v5e, 0.6B table: 11 ms per step)
    slab_per_layer: bool = False
    # the balance loss on the slab router (TrainConfig.moe_balance_coef); off: only the balance bias (DeepSeek-V3's
    # loss-free balancing) evens the load, and no softmax over all slabs is computed
    slab_balance_loss: bool = True
    slab_mesh: str = ""  # set by the Trainer (TrainConfig.slab_sharding): the table is sharded by slab over it
    # "bfloat16": store the slab tables' keys and values in bf16 (half the table traffic of the reads, the gradient
    # and the optimizer pass); the trainer rounds each update stochastically, so updates smaller than bf16's
    # resolution still count on average
    slab_param_dtype: str = "float32"
    slab_dropless: bool = False  # TPU: the dropless slab read (slab_pool.SlabTable.dropless); slab_capacity ~4
    slab_approx_top_k: bool = False  # pick slabs with lax.approx_max_k (TPU-fast; a few picks may differ)
    slab_balance_bias: bool = True  # balance slab loads with a per-slab selection bias (slab_pool._load_feedback)

    # ---- memory pool (holds the *knowledge*) ----
    use_memory: bool = True
    # Backbone layers that read from the (single, shared) pool.
    memory_layers: Tuple[int, ...] = (1,)
    # Keep the feed-forward block inside memory layers. False (default) = the
    # pool read replaces it (memory-layer style), removing a place to store
    # facts. Measured: backbone-alone accuracy 56% -> 23% on the fact task.
    memory_ffn: bool = False
    # Where the value table lives: "device" (GPU/TPU memory) or "host"
    # (host RAM, or memory-mapped files on SSD when pool_dir is set).
    pool_location: str = "device"
    pool_dir: str = ""
    # Filled in by the Trainer: registry name of the HostPool (host mode).
    host_pool: str = ""
    # Filled in by the Trainer: registry name of the mesh of a row-sharded
    # pool (TrainConfig.pool_sharding).
    pool_mesh: str = ""
    # Filled in by the Trainer under data parallelism: registry name of the
    # mesh, so Pallas kernels (which XLA cannot partition) run per device.
    dp_mesh: str = ""
    # Product-key pool: the pool has n_sub_keys**2 trainable value slots.
    n_sub_keys: int = 64
    # Independent router heads; each head fetches `top_k` slots.
    pool_heads: int = 4
    # Query/key dimension per head (split in two halves for product keys).
    d_key: int = 64
    # Dimension of each stored knowledge vector.
    d_value: int = 128
    # Number of slots fetched per head per token.
    top_k: int = 16
    # Keep the heads' reads apart (concatenated, pool_heads * d_value wide) instead of summing them into one
    # d_value vector, so what different heads fetch doesn't overlap in the same dimensions. Not with the
    # owner read of a sharded pool (pool_shard_read=owner sums over heads at the owners).
    pool_head_concat: bool = False
    # >0: the pool's rows are tiny experts (PEER, He 2024): a row is [u (pool_peer_dim) | v] and a read adds
    # sum_f w_f * gelu(q_h . u_f) * v_f. Each row then has its own input weights u; otherwise when a row fires is
    # set only by its two sub-keys, which it shares with every row in the same product-key row or column.
    # Same table size: the read is d_value - pool_peer_dim wide. Needs pool_peer_dim == d_key (u meets the
    # head's router query) and a pool on the device.
    pool_peer_dim: int = 0
    # >1: neighbour-block reads. Each of a head's top_k picks (a, b) brings the aligned block of this many adjacent
    # rows (a, b0 .. b0 + B - 1), each weighted by its own score: B times the rows per token for about the cost of
    # one contiguous read, every row of a block learns at every read of it (B times the updates per row), and rows
    # read together can come to hold related knowledge. Needs n_sub_keys % pool_read_block == 0 and the XLA router.
    pool_read_block: int = 1
    # Training only: drop each fetched row except a head's best match with this probability (the read's weights
    # are renormalized over the rows kept), so a fact can't rely on one exact combination of rows. Aimed at
    # recall under new wordings (generalization) rather than memorizing one sentence pattern.
    pool_read_dropout: float = 0.0
    # Dtype the pool rows are read in during training: "bfloat16" reads every row from a bfloat16 copy of the
    # table, made once per step and shared by the memory layers (the values, their gradients and the optimizer
    # stay float32). Gathers are bound by the bytes per row: v5e, 524k rows of 512 per memory layer, fetch +
    # weighted sum 9.9 -> 3.0 ms (1,024-wide 15.8 -> 4.3), plus 0.33 ms for the copy of a 33.5M-value table.
    pool_read_dtype: str = "float32"
    # Scale of Gumbel noise added to routing scores while training
    # (exploration; prevents the router from locking onto a few slots early).
    # It must stay small next to the gaps between top routing scores, which
    # shrink as n_sub_keys grows. At 1.0 on Ultra-FineWeb (512 sub-keys) only
    # 0.4% of the slots read in training were the ones inference reads: the
    # pool learned nothing and the backbone ignored it. At 0.1 about 90% match
    # and the pool is used; the fact task reached 100% (99.99% at 1.0).
    # Watch pick_agreement in the training log.
    routing_noise: float = 0.1
    # Initial inverse temperature for cosine routing scores (learnable).
    init_temperature: float = 10.0
    # Lower bound of the learnable temperature, and whether the balance loss
    # may change it (see MemoryPool). With the old values (1.0, True) the
    # temperature fell to 1.0 in 7 of 9 fact-task runs: near-uniform mixing,
    # routing concentrated on 27-52% of the pool, 75.8-99.5% accuracy. With
    # these defaults 6 of 6 runs reached 99.92-99.99% with 99.95-100% of the
    # pool active (experiments/memorization_ablation.py).
    min_temperature: float = 10.0
    balance_temperature_grad: bool = False
    max_temperature: float = 100.0
    # Scale routing scores by each query's length (per-token sharpness).
    router_query_scale: bool = False
    # Initial pool values are normal(0, value_init_scale / sqrt(d_value));
    # 0 starts the pool at zero. It did not change whether the backbone used
    # the pool on Ultra-FineWeb (routing noise was the cause, see above).
    value_init_scale: float = 1.0
    # Measure balance-loss usage on noise-free picks (a second sub-key top-k
    # per memory layer). False reuses the training picks: cheaper, and with
    # small routing noise nearly the same; pick_agreement is then NaN.
    balance_on_clean_picks: bool = True

    # Dtype of the backbone's matmuls ("float32", "bfloat16", "float16").
    # Parameters, residual stream, layer norms, routing and the pool stay
    # float32. float16 (for GPUs without bf16, e.g. T4) trains with dynamic
    # loss scaling. T4, d512 x 6 dense: the float32 step is bound by matmuls.
    compute_dtype: str = "float32"
    # Attention softmax in float32 when compute_dtype is 16-bit (Flax's
    # force_fp32_for_softmax). Two long bfloat16 pool runs had their gradient
    # norm blow up in the first layers late in training.
    attn_fp32_softmax: bool = True
    # Attention kernel: "xla" (scores materialised, as Flax computes them),
    # "splash" (Pallas flash-style kernel on TPU: memory O(T), needs T a
    # multiple of 128), "fused" (attention_pallas.py: whole-sequence Pallas
    # kernel for T <= 512, two 64-dim heads per block), "auto" (on TPU: splash
    # from 512 tokens on, fused below when the heads fit, else xla).
    attention: str = "auto"
    # Positions: "learned" (a trained [max_len, d_model] table added to the
    # embeddings; the 368M run) or "rope" (rotary embedding on queries and
    # keys, no table). A learned table can be stretched to a longer max_len
    # when a run starts from a checkpoint (TrainConfig.init_from).
    pos_encoding: str = "learned"
    rope_base: float = 10000.0
    # Attention kind (memory_pool_model/latent_attention.py): "mha" (the heads' keys and values cached in full, 2 x
    # d_model values per token and layer) or "latent" (DeepSeek's multi-head latent attention: a layer caches one
    # kv_latent-wide vector per token plus a kv_rope_dim rotary key shared by the heads; needs pos_encoding rope and
    # d_model / n_heads > kv_rope_dim). With "latent", kv_share > 1 lets that many layers of the same kind (local
    # or global) read one layer's latent, each with its own projections of it.
    attn_kind: str = "mha"
    kv_latent: int = 256
    kv_rope_dim: int = 64
    kv_share: int = 1
    # >0: local attention: a layer attends to the last attn_window tokens only (its cache stops growing there),
    # except every global_every-th layer (layers global_every - 1, 2 * global_every - 1, ...), which sees the whole
    # context (0: every layer local). Either attention kind.
    attn_window: int = 0
    global_every: int = 0
    # attn_kind "compressed" (memory_pool_model/compressed_attention.py, after DeepSeek-V4.1-Flash): the first layer
    # of every kv_share layers compresses each kv_compress tokens into one kv_latent-wide entry (FP4 with kv_fp4)
    # that its group reads as keys and values; every layer adds its own kv_swa-token sliding window (FP8 with
    # kv_fp8_window). idx_topk > 0: an idx_dim-wide indexer picks that many entries per query (D5); 0: all (D4).
    kv_compress: int = 2
    kv_swa: int = 128
    kv_fp4: bool = True
    kv_fp8_window: bool = True
    idx_topk: int = 0
    idx_dim: int = 64
    # compressed: MLA-style per-head key / value projections of the entries (head width d_model / n_heads); the
    # cache is unchanged (decoding folds them into the query / output)
    kv_head_proj: bool = False
    # kv_head_proj: RMSNorm of each head's query and (non-rotary) key
    kv_qk_norm: bool = False

    @property
    def pool_size(self) -> int:
        return self.n_sub_keys**2


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # The pool learns slower than a dense backbone (it must settle where each
    # fact lives, and a slot only learns when read). Fact task, 2 seeds:
    # 3,000 steps left 257-357 facts wrong, 6,000 left 1-8.
    steps: int = 6000
    batch_size: int = 64
    lr: float = 3e-3
    warmup_steps: int = 200
    weight_decay: float = 0.01
    # Weight-decay the pool read path (router, read gate, read projection).
    # Turning it off did not change pool use on Ultra-FineWeb.
    decay_pool_path: bool = True
    grad_clip: float = 1.0
    # Adam beta2 for the dense parameters (the pool's lazy Adam keeps
    # 0.999). 0.95 is the usual choice for long language-model runs: with
    # 0.999 one of three d512 x 6 pool runs (bfloat16, 120k steps) had its
    # gradient norm grow from 0.3 to 1e4 after 90k steps and lost 0.34 nats.
    adam_b2: float = 0.999
    # Attention key biases add the same amount to all of a query's scores,
    # which softmax ignores: their true gradient is zero, but Adam turns
    # rounding noise into full-size steps and they drift (layer 1's grew
    # from norm 2.3 to 9.7 in 10k steps of the 368M longer-context runs).
    # Once the bias dominates the bfloat16 keys, attention breaks (grad
    # norm 0.2 -> 100+ in layer 1). Their updates are dropped; init_from
    # sets them to zero, which leaves the model's outputs unchanged.
    freeze_key_bias: bool = True
    # Parameters whose updates are dropped: comma-separated path prefixes,
    # e.g. "attn_1/query,attn_1/key,ln_attn_1". Continuing the 368M model at
    # 1,024 tokens, layer 1's attention scores grew without bound (score
    # spread 12.7 -> 70.7 in 500 steps, a head's entropy 2.65 -> 0.24) and
    # training spiked, at every learning rate tried: freezing that layer's
    # query/key projections and their LayerNorm bounds the scores.
    freeze_params: str = ""
    # Learning-rate shape after the linear warmup, down to min_lr_frac * lr:
    # "cosine" over the remaining steps, or "wsd" (warmup-stable-decay): held
    # at lr, then a linear decay over the last decay_frac of the steps. A wsd
    # run can be cut short by starting the decay from any checkpoint.
    lr_schedule: str = "cosine"
    decay_frac: float = 0.2
    min_lr_frac: float = 0.1
    # Pool values are updated sparsely (only fetched rows get gradient), so
    # they get a larger learning rate than the backbone.
    pool_lr_mult: float = 3.0
    # "same": the pool values follow the backbone's schedule (times
    # pool_lr_mult); "constant": they stay at lr * pool_lr_mult after the
    # warmup, so rows first read late in training still learn at full rate.
    # Needs sparse_pool_updates.
    pool_lr_schedule: str = "same"

    # ---- anti-collapse ----
    # Switch-style load-balancing loss on the router (sub-key) distribution.
    balance_coef: float = 0.01
    moe_balance_coef: float = 0.01  # ModelConfig.moe_experts: weight of the experts' load-balance loss
    # ModelConfig.idx_topk: weight of the indexer's KL to the attention it stands in for (its parameters only)
    idx_kl_coef: float = 1.0
    # ModelConfig.slab_slabs: train the slab table with RMSprop keeping one second moment per row (no momentum), at
    # lr * pool_lr_mult, instead of AdamW: optimizer state ~1/d of the table instead of 2x it
    slab_rowwise: bool = False
    # ModelConfig.slab_balance_bias: per step, each slab's selection bias moves this much against its load
    # (down if it got more picks than the mean, up if fewer)
    slab_bias_rate: float = 0.01
    # False: leave the slab table out of the global-norm gradient clipping (one pass over the whole table less, 3.6 ms
    # at 0.6B on v5e); slab_rowwise normalises each row's update by that row's gradient RMS anyway
    slab_in_clip: bool = True
    # data parallelism: shard the slab tables by slab over the devices; each device reads its own slabs for every
    # device's tokens (two all_to_alls per read) and keeps its slabs' gradients (no table-sized all-reduce).
    # slab_shard_capacity: room per device pair, as a multiple of the mean (requests past it are dropped).
    slab_sharding: bool = False
    slab_shard_capacity: float = 1.5
    # Pushes sub-keys apart so they tile the query space.
    key_diversity_coef: float = 0.01
    # EMA decay for tracked sub-key / slot usage.
    usage_ema_decay: float = 0.99
    # Every `revive_every` steps, sub-keys whose EMA usage is below
    # `revive_threshold * uniform_usage` are re-initialised onto live queries.
    revive_every: int = 100
    revive_threshold: float = 0.1
    # Stop reviving after this fraction of training so the pool can settle.
    revive_until: float = 0.8
    # Anneal the routing noise linearly from full strength at this fraction
    # of training to zero at `noise_anneal_end`, so the last steps train on
    # the same (clean) rows inference reads. 1.0 = keep the noise on.
    noise_anneal_start: float = 1.0
    noise_anneal_end: float = 1.0

    # ---- make the pool, not the backbone, carry the knowledge ----
    # Block answer-loss gradients through the residual/FFN path of memory
    # layers; earlier backbone weights learn only via the router -> pool read.
    route_through_pool: bool = False
    # Extra pass with the pool switched off: push that prediction toward
    # uniform on scored tokens, so the backbone can't answer on its own.
    nopool_kl_coef: float = 0.0
    # Same extra pass, penalising -log(1 - p_correct): the backbone is only
    # punished for knowing the right answer by itself.
    # Default 1.0: with memory_ffn=False this moved the fact task to 97.9%
    # accuracy with the pool and 1.8% without it. That low no-pool number is
    # what the penalty trains for; eval acc_shuffled_pool is the independent
    # check. The CLI turns it off for --task text/tokens (every token scored).
    nopool_true_coef: float = 1.0
    # Warm starts: switch the options above on only after this many steps
    # (0 = from the start, or never for the *_after_step switches).
    nopool_after_step: int = 0
    route_after_step: int = 0
    # Two-stage training: after this step the backbone is frozen and only
    # the pool path (pool, router, read gate/projection) keeps learning.
    freeze_backbone_after_step: int = 0
    # Update only the pool's value vectors (everything else frozen): adding
    # knowledge to a trained model by writing to the pool alone.
    pool_values_only: bool = False

    # ---- scale ----
    # Update only the pool rows fetched this step (lazy Adam). Gradient and
    # optimizer work then scale with rows used, not with pool size.
    sparse_pool_updates: bool = True
    # Optimizer for the pool values: "adam" (default; lazy Adam on the rows
    # read each step, 2 moments per value, so state is 2x the table) or
    # "rowwise_adagrad" (1 float per row, ~1x the table in total, for pools
    # too big to hold 3x). Row-wise Adagrad's step shrinks as a row gets
    # read, so often-read rows nearly stop learning: on TinyStories lazy Adam
    # made the pool's gain 4x larger (4,000 steps, loss 1.776 vs 1.835; dense
    # backbone 1.857). Fact task, 2 seeds: 100% with either (Adagrad 99.99%).
    # (With the old recipe Adagrad had looked better: 99.8% vs 97.9%.)
    # "rowwise_adam": also 1 float per row, an EMA of the row's mean squared gradient (Adam's second moment
    # shared by the row's values, no first moment), so the step doesn't shrink as a row keeps being read.
    pool_optimizer: str = "adam"
    # How the sparse update gathers the fetched rows' gradients: "dense"
    # scatter-adds them into a zero [pool_size, D] table and updates the
    # touched rows with a masked pass over the table (no sort; faster on
    # TPU, but its work grows with pool size; data parallel all-reduces the
    # table); "unique" sorts the fetched slots and works on those rows only
    # (host pools, very large pools). "auto": dense for a device pool on TPU
    # (one v5e: 19 + 2 ms vs 32 ms per step), unique elsewhere.
    pool_row_grads: str = "auto"
    # With data_parallel: shard the pool values (and their Adam moments) by
    # rows across the devices instead of replicating them; only the rows read
    # move between devices (sharded_pool.py). Buckets hold capacity x the
    # average reads per device pair; overflowing reads are dropped and logged
    # (shard_dropped).
    pool_sharding: bool = False
    # FSDP for the backbone (with data_parallel): every backbone weight of at least fsdp_min_size values, and its
    # optimizer moments, is sharded over the devices on its first axis the device count divides (XLA gathers
    # the weights where they are used), so a ~1B backbone's weights + Adam state need 1/8 of the memory per chip.
    fsdp: bool = False
    fsdp_min_size: int = 1 << 18
    # Recompute each layer's activations in the backward pass instead of keeping them: only the residual
    # stream after each layer and the pool reads are saved (memory for long contexts / big batches, ~1/3 more
    # compute).
    remat: bool = False
    # what remat keeps for the backward ("full": the residual stream and pool reads only, recomputing each layer;
    # "ffn": every matmul output but the FFN's 4x-wide one, recomputing one matmul + gelu per layer; "dots":
    # every matmul output, recomputing only elementwise work)
    remat_policy: str = "full"
    # Gradient accumulation: each step splits its batch_size sequences into this many microbatches, runs them one
    # after another and makes one optimizer update with their mean gradient (same as one batch of batch_size,
    # with the activation memory of one microbatch). batch_size must divide by it (and, under data parallelism,
    # by it times the device count). Not with a host pool, pool_sparse_update, or pool_row_grads "unique".
    grad_accum: int = 1
    # gradients of bf16 weights (bf16 slab tables) add up in bf16 across the microbatches, not float32: half the
    # traffic over table-sized gradients (slab model x2, v5e-8: -1.5% step time)
    grad_accum_bf16: bool = False
    # Loss from the final hidden states and the tied embedding in one Pallas kernel (ce_pallas.py): the
    # [tokens, vocab] logits never reach HBM (TPU; also off TPU in interpret mode, slowly). Same loss, acc and
    # logit_max; the logits keep their f32 accumulation instead of being rounded to bf16 first.
    fused_ce: bool = False
    pool_shard_capacity: float = 2.0
    # With pool_sharding + pool_shard_read=owner + pool_optimizer=rowwise_adam: update just the rows read this
    # step (sharded_pool.sparse_rowwise_adam) instead of a masked pass over each device's whole share of the
    # table. Same update; at 6.7B values (838M per v5e chip) the passes and their full-size temporaries cost
    # ~65 ms per step and the memory for a larger batch.
    pool_sparse_update: bool = False
    # How a sharded pool is read in training: "rows" sends every read row to
    # the device that asked (sharded_pool.fetch); "owner" sends the requests to
    # the rows' devices, which return per-token partial reads and compute their
    # rows' gradient in place (sharded_pool.read). pool_shard_comm: dtype of the
    # partial reads and read gradients sent ("float32" or "bfloat16").
    pool_shard_read: str = "rows"
    pool_shard_comm: str = "float32"
    # Split each batch across all local devices (data parallel).
    data_parallel: bool = False
    # Cloud TPU Multislice (with data_parallel; several slices joined over the data-centre network, DCN).
    # "auto": a two-level ("dcn", "data") mesh when the devices belong to more than one slice, else the usual
    # one-level mesh (a single-slice run is unchanged); "off": always the one-level mesh; a number N > 1: split
    # the devices into N groups as if they were slices (tests on CPU or on one slice). Inside a slice everything
    # runs as on one slice (FSDP, slab tables and their all-to-all over "data", on ICI); across slices it is pure
    # data parallelism: weights and optimizer state replicated, each slice runs every microbatch on its share of
    # the batch, and the gradients are averaged over DCN once per optimizer step (multihost.per_slice). Dense
    # backbone and slab tables only (not the product-key pool, use_memory).
    multislice: str = "auto"
    # dtype of that gradient average over DCN: "float32", or "bfloat16" (half the DCN bytes; a float32 gradient is
    # rounded to bf16 for the exchange only, bf16 gradients are sent as they are either way)
    multislice_grad_dtype: str = "float32"
    # multislice with grad_accum > 1: run the last microbatch outside the microbatch loop, so the DCN gradient
    # average can overlap its backward pass (each weight's exchange starts once its last gradient exists) instead
    # of waiting for the whole step's compute; same math, one more copy of the microbatch in the compiled step
    multislice_overlap: bool = False
    # Save a resumable checkpoint every N steps (0 = only at the end).
    checkpoint_every: int = 0
    # Start a new run from another run's weights: a <save>.state (or
    # <save>.state-<step>) checkpoint, or a final <save> params file. The
    # new run has its own step count, schedule and fresh optimizer state;
    # the pool usage statistics carry over. A run that has its own
    # checkpoint resumes from that instead. A learned position table shorter
    # than this run's max_len is extended: "interpolate" stretches it,
    # "copy" repeats it (Longformer, Beltagy et al. 2020). Measured on the
    # 86k-step 256-token model (val ce, 2.52 at 256): stretched 2x to 512
    # it keeps 2.56 (2.47 on positions 256-512); stretched 8x to 2048, 5.23;
    # copied, every position past 256 is at chance (6.3-7.4). Double the
    # context per run with "interpolate" (and see freeze_params below).
    init_from: str = ""
    init_pos_extend: str = "interpolate"
    # --task stream: continue the token stream after the one the checkpoint
    # was reading (the rest of its current block is skipped, nothing is read
    # twice), instead of from the start
    init_continue_stream: bool = True

    # Checkpoints are written by a background thread; training waits only
    # for the copy of the state to host memory.
    async_checkpoint: bool = True

    seed: int = 0
    log_every: int = 100  # console line
    eval_every: int = 500
    # sequences per eval batch (0 = batch_size). Long contexts need fewer: the eval step runs the model three
    # times (pool, no pool, shuffled pool) next to the training state.
    eval_batch_size: int = 0
    # <save>.metrics.jsonl: one JSON line every N steps with every metric of
    # that step (read one step late, so logging doesn't stall the device)
    metrics_every: int = 1
    # gradient norm per module kind and per layer in the metrics (gn_attn, gn_layer3, ...)
    log_grad_groups: bool = True
    # param_norm, update_norm and the gradient group norms every N steps (and on log steps); other steps skip
    # them (full passes over the weights each). 1 = every step. The clipping norm is computed every step.
    diag_every: int = 1
    # Every N steps, generate text from the current weights on the CPU in a
    # separate process (needs a tokenizer; 0 = off). Training doesn't wait.
    sample_every: int = 0
    keep_checkpoints: int = 3  # also keep <save>.state-<step> of the last N checkpoints (0: only the latest)
    # Final params and checkpoint of a finished run: "sync" = written by the
    # trainer before it exits; "background" = staged in RAM (/dev/shm) and
    # written by a detached process (memory_pool_model.final_write), so the
    # accelerators are free at once. A deadline stop always writes synchronously.
    final_write: str = "sync"
    # dtype of the pool's Adam moments in checkpoints ("bfloat16": ~1/3 smaller
    # checkpoints of a big pool; training keeps float32, resume casts back)
    checkpoint_pool_moments: str = "float32"
    # Before writing a checkpoint, delete the previous one if <save dir>/remote_synced
    # (written by scripts/train_stream.sh after an upload) says it is already on the
    # remote: RAM then holds one checkpoint, not two, while the next is written.
    # A crash before the new one is installed leaves none locally; the supervisor
    # downloads the newest from the remote before restarting.
    checkpoint_drop_uploaded: bool = False
    # "single": one <save>.state file, gathered to and written by process 0. "sharded": <save>.ckpt/, every
    # process writes its own shards of the state (memory_pool_model.sharded_ckpt; resumable on another host
    # count). A gs:// --save is always sharded. Multi-host runs of a big model want "sharded".
    checkpoint_format: str = "single"
    # multi-host: the processes agree whether to stop (SIGTERM, preemption notice, deadline) every this many
    # steps (a tiny collective). A spot preemption leaves ~30 s, so with multi-second steps keep it small.
    stop_check_every: int = 10
    sample_tokens: int = 48
    sample_repetition_penalty: float = 1.3  # > 1: samples avoid repeating tokens already in the text
    sample_cpus: int = 16  # cores for the sample process (0 = all)
