# 04 — Training, Checkpointing, & Sampling

## 1. Training Loop (`src/nanogpt/train.mojo`)

Each training step executes:
1. **Zero gradients** (`gpt.zero_grad(ctx)`).
2. **Gradient accumulation**: Runs `grad_accum_steps` micro-batches of `(forward, backward)`, scaling accumulated gradients by `1 / grad_accum_steps`.
3. **Global-norm gradient clipping**: Computes $\|\mathrm{d}\theta\|_2 = \sqrt{\sum \|\mathrm{d}w\|_2^2}$ across all parameter tensors via `grad_norm_sq_into` into a single GPU scratch buffer (one `ctx.synchronize()` per step). If $\|\mathrm{d}\theta\|_2 > \text{grad\_clip}$, scales all gradients by $\text{grad\_clip} / \|\mathrm{d}\theta\|_2$.
4. **Learning-rate schedule (`get_lr`)**: Linear warmup for `warmup_iters` steps, followed by cosine decay down to `min_lr` at `lr_decay_iters`.
5. **Decoupled AdamW (`kernels/optimizer.mojo`)**:
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
   $$\theta_t = \theta_{t-1}(1 - \eta \lambda) - \eta \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon}$$
   *(Weight decay $\lambda$ is applied to 2D weight matrices and embeddings, and set to `0.0` for 1D LayerNorm weights and biases.)*

## 2. `NGPT` Binary Checkpoint Format (`checkpoint.mojo` & `scripts/export_gpt2.py`)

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
| `44..48` | `int32` | `flags` (bit `0` = `1` when `AdamWState` `m`, `v` follow weights) |

`train.mojo` saves v2 checkpoints with optimizer state (`save_checkpoint_with_opt`) and supports resuming via `--resume <ckpt>`. HuggingFace GPT-2 uses `Conv1D` layers stored as `(in_features, out_features)`, whereas `nanogpt.mojo` uses `matmul_nt` expecting `(out_features, in_features)`. `scripts/export_gpt2.py` exports v1 checkpoints and transposes `c_attn`, `c_proj`, `mlp.c_fc`, and `mlp.c_proj` weights during export.

## 3. Autoregressive Sampling (`src/nanogpt/sample.mojo`)

At each generation step:
1. Slice the last `min(len(seq), block_size)` tokens and run `gpt.forward(ctx, window, [], train_mode=False, seed=0)`.
2. Read the last position's logits (`logits[(len(window) - 1) * V : len(window) * V]`).
3. Divide by `temperature` (or take `argmax` if `temperature <= 0`), mask all logits below the `top_k`-th largest value, compute softmax, and sample the next token ID.
