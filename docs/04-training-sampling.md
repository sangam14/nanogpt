# 04 — Training, Checkpointing, Evaluation & Sampling

## 1. Unified CLI Dispatcher (`src/nanogpt/cli.mojo`)

Every workflow routes through one top-level CLI with shared validation and `--help` support (`src/nanogpt/cli_args.mojo`):

- `cli.mojo train`: Trains LM (`gpt`, `moe`, `mamba`, `rnn`, `lstm`, `mtp`) or Vision (`vit`, `mixer`, `resnet`, `dit`) models on prepared datasets (`data/*/prepare.py`).
- `cli.mojo eval`: Evaluates saved GPT checkpoints on `val.bin` or `train.bin`, reporting mean cross-entropy loss and perplexity ($\exp(\mathcal{L})$).
- `cli.mojo sample`: Runs autoregressive generation using `KVCache` (`--kv-cache true`, default) or full-context passes (`--kv-cache false`), plus Speculative Decoding when `--draft-ckpt` is passed.
- `cli.mojo bench`: Benchmarks single architectures (`--arch <name>`) or all 9 architectures (`--arch all`) on real TinyShakespeare / CIFAR-10 data with `ctx.synchronize()` timing.

## 2. Training Loop (`src/nanogpt/train.mojo`)

Each GPT training step executes:
1. **Zero gradients** (`gpt.zero_grad(ctx)`).
2. **Dataloading**:
   - Standard random sampling (`Dataset.get_batch`), OR
   - **Packed + Prefetched batching** (`--packed true`): builds `PackedDataset` -> `PrefetchLoader`, passing document IDs (`doc_ids`) into `gpt.forward(..., doc_ids)` so causal attention never crosses document boundaries.
   - **RoPE** (`--use-rope true`): disables additive `wpe` and rotates $Q, K$ heads on Metal GPU instead.
3. **Gradient accumulation**: Runs `grad_accum_steps` micro-batches of `(forward, backward)`, scaling accumulated gradients by `1 / grad_accum_steps`.
4. **Global-norm gradient clipping**: Computes $\|\mathrm{d}\theta\|_2 = \sqrt{\sum \|\mathrm{d}w\|_2^2}$ across all parameter tensors via `grad_norm_sq_into` into a single GPU scratch buffer (one `ctx.synchronize()` per step). If $\|\mathrm{d}\theta\|_2 > \text{grad\_clip}$, scales all gradients by $\text{grad\_clip} / \|\mathrm{d}\theta\|_2$.
5. **Learning-rate schedule (`get_lr`)**: Linear warmup for `warmup_iters` steps, followed by cosine decay down to `min_lr` at `lr_decay_iters`.
6. **Decoupled AdamW (`kernels/optimizer.mojo`)**:
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
   $$\theta_t = \theta_{t-1}(1 - \eta \lambda) - \eta \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon}$$
   *(Weight decay $\lambda$ is applied to 2D weight matrices and embeddings, and set to `0.0` for 1D LayerNorm weights and biases.)*

Vision training (`src/nanogpt/train_vit.mojo`) supports `vit`, `mixer`, `resnet`, and `dit`, using real DDPM linear forward noising ($x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t}\epsilon$) on CIFAR-10 images for Diffusion Transformer training (`make_ddpm_noisy_batch`).

## 3. `NGPT` Binary Checkpoint Format (`checkpoint.mojo` & `scripts/export_gpt2.py`)

Both Mojo training checkpoints and exported HuggingFace GPT-2 weights share one 48-byte little-endian header followed by raw `float32` tensors:

| Offset | Type | Field |
|---|---|---|
| `0..4` | `char[4]` | Magic `"NGPT"` |
| `4..8` | `int32` | Format version (`1` = weights only, `2` = weights + optional `AdamWState`) |
| `8..28` | `5 × int32` | `block_size`, `vocab_size`, `n_layer`, `n_head`, `n_embd` |
| `28..32` | `int32` | `bias` (`1` or `0`) |
| `32..36` | `float32` | `dropout` |
| `36..40` | `int32` | `step` |
| `40..44` | `float32` | `val_loss` |
| `44..48` | `int32` | `flags` (bit `0` = `1` when `AdamWState` `m`, `v` follow weights; bit `1` = `use_rope`) |

`train.mojo` saves v2 checkpoints with optimizer state (`save_checkpoint_with_opt`) and supports resuming via `--resume <ckpt>`. HuggingFace GPT-2 uses `Conv1D` layers stored as `(in_features, out_features)`, whereas `nanogpt.mojo` uses `matmul_nt` expecting `(out_features, in_features)`. `scripts/export_gpt2.py` exports v1 checkpoints and transposes `c_attn`, `c_proj`, `mlp.c_fc`, and `mlp.c_proj` weights during export.

## 4. Autoregressive, KV-Cached, & Speculative Sampling (`src/nanogpt/sample.mojo`, `speculative.mojo`)

1. **KV-Cached decoding (`generate_tokens_kv`, default `--kv-cache true`)**: Prefills the prompt once via `forward_kv_step`, then decodes 1 token per step in $O(T)$ attention work (rolling the cache window if `pos >= block_size`).
2. **Full-context decoding (`generate_tokens`, `--kv-cache false`)**: Evaluates `gpt.forward` over the last `min(len(seq), block_size)` tokens each step.
3. **Speculative decoding (`--draft-ckpt`, `--gamma`)**: Drafts $\gamma$ tokens with the smaller model + `KVCache`, verifies all $\gamma$ tokens in one parallel `target.forward` call, and applies exact rejection sampling (`speculative_generate`).
4. **Logit sampling (`_sample_next_token`)**: Divides by `temperature` (or takes `argmax` if `temperature <= 0`), keeps top-`k` logits, computes softmax, and draws from the CDF with deterministic LCG PRNG.
