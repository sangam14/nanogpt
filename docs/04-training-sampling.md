# 04 — Training Dynamics, Checkpointing, Evaluation & Sampling

> **Goal of this lesson:** Understand what turns raw gradients into stable convergence — learning-rate schedules, gradient accumulation, decoupled AdamW weight decay, binary checkpoints, perplexity evaluation, and fast token generation.

---

## 1. The Unified CLI Workflow (`src/nanogpt/cli.mojo`)

Every training, evaluation, generation, and benchmarking command routes through [cli.mojo](../src/nanogpt/cli.mojo) using shared strict validation in [cli_args.mojo](../src/nanogpt/cli_args.mojo):

```mermaid
flowchart LR
    PREP["1. python3 data/.../prepare.py<br/>Creates real train.bin / val.bin / meta.json"] --> TRAIN["2. cli.mojo train<br/>Trains model on Metal GPU & saves NGPT v2 ckpt"]
    TRAIN --> EVAL["3. cli.mojo eval<br/>Computes val loss & perplexity exp(loss)"]
    TRAIN --> SAMPLE["4. cli.mojo sample<br/>Generates text via KV Cache or Speculative Decoding"]
    PREP --> BENCH["cli.mojo bench<br/>Times ms/step & tok/s or img/s on real batches"]
```

---

## 2. Why Training Is More Than Subtracting Gradients (`train.mojo`)

If you just run `w -= lr * dw`, Transformers diverge or plateau. Inside `src/nanogpt/train.mojo`, five interlocking safeguards keep training stable:

### A. Gradient Accumulation (`--grad-accum`)
Suppose your GPU fits `batch_size = 8` sequences, but optimization behaves best with an effective batch size of `32`:
1. Zero `grads` once (`gpt.zero_grad(ctx)`).
2. Loop `grad_accum = 4` micro-batches, calling `forward` and `backward`. Because `matmul_tn(..., accumulate=True)` and `embedding_bwd` **add (`+=`)** gradients into `grads`, the gradients sum cleanly across all 4 micro-batches!
3. Scale all accumulated gradients by `1 / grad_accum` (`_scale_all_grads`) before stepping AdamW.
Result: mathematically identical gradients to `batch_size = 32` using `1/4` the memory!

### B. Global-Norm Gradient Clipping
Occasionally an awkward batch triggers a huge outlier gradient spike that destroys months/hours of learned weights. Instead of clipping parameters independently (which changes gradient *direction*), `_compute_global_grad_norm` computes one scalar Euclidean norm across *all* parameters:
$$\|g\|_2 = \sqrt{\sum_p \sum_i g_{p, i}^2}$$
If $\|g\|_2 > \text{grad\_clip}$ (`1.0` default), every gradient is scaled uniformly by $\text{grad\_clip} / \|g\|_2$ — preserving the exact optimization direction while capping step size! We accumulate squared norms per tensor into a small GPU scratch array so we do **only one `ctx.synchronize()`** per step.

### C. Linear Warmup + Cosine LR Decay (`get_lr`)
```text
LR ^
lr |      /\
   |     /  \__
   |    /      \___
min|___/           \___
   +--------------------> step
      warmup    cosine decay
```
- **Warmup (`step < warmup_iters`):** At step 1, Adam's variance estimate $v_t$ is noisy and attention entropy is uniform; ramping LR linearly from near `0` up to `lr` lets $v_t$ stabilize safely.
- **Cosine Decay:** Smoothly shrinks learning rate down to `min_lr` (`~0.1 * lr`) so the model settles into sharper, lower-loss minima near the end of training.

### D. Decoupled AdamW (`kernels/optimizer.mojo`)
Regular SGD takes huge steps along noisy coordinates and tiny steps along gentle ones. **AdamW** adapts per-parameter step size using exponential moving averages of the 1st moment (momentum $m_t$) and 2nd moment (uncentered variance $v_t$):
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$\theta_t = \theta_{t-1}(1 - \eta \lambda) - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

**Why *decoupled* weight decay ($\lambda$) and why exclude LayerNorm/biases?**
- Unlike L2 regularization inside $g_t$, decoupled decay shrinks $\theta$ proportionally *outside* Adam's $1/\sqrt{\hat{v}_t}$ denominator.
- Shrinking LayerNorm gains $\gamma$ or biases toward zero destroys layer normalization scale, so `step_adamw` passes `weight_decay = 0.0` for all 1D weights (`ln_w`, `ln_b`, linear biases) and applies weight decay only to 2D embeddings and projection matrices!

---

## 3. Binary Checkpoints (`checkpoint.mojo`) & GPT-2 Interop

Training runs save checkpoints in our compact 48-byte-header **`NGPT` binary format**:

| Byte Offset | Type | Field | Purpose |
|---|---|---|---|
| `0..4` | `char[4]` | `"NGPT"` | Magic signature |
| `4..8` | `int32` | `version` | `1` = weights only (exported GPT-2), `2` = weights + AdamW `m, v` |
| `8..28` | `5 × int32` | Architecture | `block_size`, `vocab_size`, `n_layer`, `n_head`, `n_embd` |
| `28..32` | `int32` | `bias` | `1` if layers use biases, else `0` |
| `32..36` | `float32` | `dropout` | Training dropout probability |
| `36..40` | `int32` | `step` | Last completed optimization step |
| `40..44` | `float32` | `val_loss` | Best recorded validation loss |
| `44..48` | `int32` | `flags` | Bit `0` = includes `AdamWState` (`m, v`); Bit `1` = `use_rope` |

- **Seamless Resume (`--resume ckpt.ckpt`):** Loading a v2 checkpoint restores weights **and** AdamW momentum/variance buffers (`m`, `v`) plus exact `step` and `best_val` so resumed training picks up cleanly without an Adam variance shock!
- **HuggingFace GPT-2 Weight Export (`scripts/export_gpt2.py`):** OpenAI/HuggingFace GPT-2 stores `Conv1D` weights as `(in_features, out_features)`, whereas our Metal `matmul_nt` computes $X W^\top$ expecting `(out_features, in_features)`. `export_gpt2.py` transposes `c_attn`, `c_proj`, `mlp.c_fc`, and `mlp.c_proj` offline when creating `NGPT` v1 files.

---

## 4. Evaluation (`eval`) & Sampling (`sample.mojo`)

### Understanding Perplexity in `eval`
When running:
```bash
pixi run mojo -I src src/nanogpt/cli.mojo eval --ckpt ckpt_shakespeare.ckpt --split val
```
it averages cross-entropy loss $\mathcal{L}$ across `--eval-iters` validation batches (with dropout turned off, `train_mode=False`) and prints **perplexity** $\text{ppl} = \exp(\mathcal{L})$.
- **Intuition for Perplexity:** A model choosing uniformly among `65` characters has $\mathcal{L} = \ln(65) \approx 4.17 \implies \text{ppl} = 65$ ("equally confused among 65 choices"). Reaching $\mathcal{L} = 1.6 \implies \text{ppl} \approx 4.95$ means on average the model is narrowing each next character down to ~5 plausible candidates!

### Temperature, Top-k & Generation (`sample`)
At each decoding step, `_sample_next_token` shapes diversity from the predicted logit vector $z$:
1. **Temperature $T$ (`--temperature`):** Scales $z / T$ before softmax.
   - `T = 0`: Greedy `argmax` (deterministic, most probable token).
   - `T < 1` (e.g. `0.8`): Sharpens high-probability choices (more coherent).
   - `T > 1`: Flattens probabilities (more creative/random).
2. **Top-k (`--top-k 40`):** Zeros out every token outside the top `k` logits so rare garbage tokens can never be accidentally sampled.
3. **KV Cache (`--kv-cache true`):** Uses `generate_tokens_kv` for $O(T)$ incremental decoding instead of recomputing all previous tokens every step! *(Covered in depth in Lesson 06.)*

---

**Next Lesson:** [05 — Vision Transformer (`ViT`) in Mojo](05-vision-transformer.md) → see how turning an image into `64` small patches lets the exact same GPT Transformer classify CIFAR-10 images!
