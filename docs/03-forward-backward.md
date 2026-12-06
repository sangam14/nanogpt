# 03 — Calculus & Backpropagation by Hand

> **Goal of this lesson:** Derive every gradient formula implemented across `src/nanogpt/model.mojo` and `src/nanogpt/kernels/`. No black-box `.backward()` magic — by the end, you can verify every derivative yourself with numerical finite differences!

---

## How We Verify Every Gradient (`_perturb_and_check` in Tests)

Before trusting any GPU backward kernel, every test file (`test_model.mojo`, `test_kernels_nn.mojo`, `test_attention_variants.mojo`, `test_architectures.mojo`) checks analytical gradients against the **central finite difference** of the loss:
$$\frac{\partial \mathcal{L}}{\partial w} \approx \frac{\mathcal{L}(w + \epsilon) - \mathcal{L}(w - \epsilon)}{2\epsilon} \qquad (\epsilon = 10^{-3})$$
If our analytical gradient matches this ratio within tolerance, the backward kernel is mathematically exact!

---

## 1. Linear Layer (`kernels/matmul.mojo`, `elementwise.mojo`)

Every weight matrix is stored as **output rows × input columns**, $W \in \mathbb{R}^{N \times K}$, acting on batched inputs $X \in \mathbb{R}^{M \times K}$ with bias $b \in \mathbb{R}^N$.

- **Forward:** $Y_{i, j} = \sum_{k} X_{i, k} W_{j, k} + b_j \implies Y = X W^\top + b$ (`matmul_nt` + `add_bias_fwd`).
- **Backward (given upstream gradient $\mathrm{d}Y = \partial \mathcal{L} / \partial Y \in \mathbb{R}^{M \times N}$):**
  - **Input gradient:** By the chain rule, $\mathrm{d}X_{i, k} = \sum_j \mathrm{d}Y_{i, j} W_{j, k} \implies \mathrm{d}X = \mathrm{d}Y \, W$ (`matmul_nn`).
  - **Weight gradient:** $\mathrm{d}W_{j, k} = \sum_i \mathrm{d}Y_{i, j} X_{i, k} \implies \mathrm{d}W \mathrel{+}= \mathrm{d}Y^\top X$ (`matmul_tn(..., accumulate=True)`).
  - **Bias gradient:** Because $b_j$ is added to every row $i$, its total derivative sums across all $M$ rows: $\mathrm{d}b_j \mathrel{+}= \sum_{i=0}^{M-1} \mathrm{d}Y_{i, j}$ (`add_bias_bwd`).

---

## 2. LayerNorm (`kernels/layernorm.mojo`)

LayerNorm stabilizes deep networks by zero-centering and unit-scaling each token row $x \in \mathbb{R}^C$ independently, then applying learnable scale $\gamma$ and shift $\beta$:

- **Forward:**
  $$\mu = \frac{1}{C}\sum_{c=0}^{C-1} x_c, \qquad \sigma^2 = \frac{1}{C}\sum_{c=0}^{C-1} (x_c - \mu)^2, \qquad r = \frac{1}{\sqrt{\sigma^2 + \epsilon}}$$
  $$\hat{x}_c = (x_c - \mu)\, r, \qquad y_c = \hat{x}_c \gamma_c + \beta_c$$
  *(We save `mean` ($\mu$) and `rstd` ($r$) in `BlockActivations` so `backward()` doesn't recompute them!)*

- **Backward Intuition:**
  Changing a single $x_c$ doesn't just change $\hat{x}_c$ directly — it **also shifts $\mu$ and shrinks/stretches $\sigma$** for *every* channel $j$ in that row!
  Let $\mathrm{d}\hat{x}_c = \mathrm{d}y_c \gamma_c$. Differentiating through normalization cleanly subtracts out both the mean shift and variance projection:
  $$\mathrm{d}x_c = r \left( \mathrm{d}\hat{x}_c - \frac{1}{C}\sum_{j=0}^{C-1} \mathrm{d}\hat{x}_j - \hat{x}_c \cdot \frac{1}{C}\sum_{j=0}^{C-1} \mathrm{d}\hat{x}_j \hat{x}_j \right)$$
  **Geometric sanity check:** Subtracting the mean forces $\sum_c \mathrm{d}x_c = 0$, and subtracting $\hat{x}_c (\mathrm{d}\hat{x} \cdot \hat{x}) / C$ forces $\mathrm{d}x \perp \hat{x}$ — pushing along directions that were already removed by centering/scaling cannot affect a normalized vector!

  Finally, parameter gradients accumulate across all token rows:
  $$\mathrm{d}\gamma_c \mathrel{+}= \sum_{\text{rows}} \mathrm{d}y_c \hat{x}_c, \qquad \mathrm{d}\beta_c \mathrel{+}= \sum_{\text{rows}} \mathrm{d}y_c$$

---

## 3. Causal Scaled Softmax (`kernels/attention.mojo`)

Given raw score row $a_i$ for query position $i$ scaled by $s = 1/\sqrt{d_h}$ (dividing by $\sqrt{d_h}$ keeps dot-product variance near $1$ so softmax doesn't saturate into tiny gradients):

- **Forward (numerically safe):**
  Subtract row max $m_i = \max_{k \le i} (a_{i,k} s)$ before exponentiating so `exp(...)` never overflows `float32`:
  $$p_{i,j} = \begin{cases} \dfrac{\exp(a_{i,j} s - m_i)}{\sum_{k \le i} \exp(a_{i,k} s - m_i)} & j \le i \\ 0 & j > i \end{cases}$$

- **Backward Derivation:**
  For a softmax output $p_j = e^{z_j} / \sum_k e^{z_k}$, notice that $\partial p_k / \partial z_j = p_j (\delta_{jk} - p_k)$. Applying the chain rule for $\mathrm{d}p = \partial \mathcal{L} / \partial p$:
  $$\frac{\partial \mathcal{L}}{\partial z_j} = \sum_k \mathrm{d}p_k \frac{\partial p_k}{\partial z_j} = p_j \left(\mathrm{d}p_j - \sum_k p_k \mathrm{d}p_k\right)$$
  Let $\text{dot}_i = \sum_{k \le i} p_{i,k}\, \mathrm{d}p_{i,k}$ (using a shared-memory tree reduction!). Since $z_{i,j} = a_{i,j} \cdot s$:
  $$\mathrm{d}a_{i,j} = \begin{cases} p_{i,j}\, (\mathrm{d}p_{i,j} - \text{dot}_i)\, s & j \le i \\ 0 & j > i \end{cases}$$

**Sanity check:** Notice $\sum_j \mathrm{d}a_{i,j} = s \sum_j p_{i,j} \mathrm{d}p_{i,j} - s\,\text{dot}_i \sum_j p_{i,j} = 0$ because softmax probabilities always sum to $1$, so shifting all input logits by a constant produces zero change!

---

## 4. GELU Activation (`kernels/elementwise.mojo`)

Unlike ReLU (which has a sharp corner and zero gradient for $x < 0$), GPT-2 uses smooth **Gaussian Error Linear Unit (GELU)** via its tanh approximation ($k = \sqrt{2/\pi} \approx 0.79788456$, $\alpha = 0.044715$):

- **Forward:**
  $$u = k(x + \alpha x^3), \qquad t = \tanh(u), \qquad y = \frac{1}{2} x (1 + t)$$
- **Backward:** By the product rule and $\frac{\mathrm{d}}{\mathrm{d}u}\tanh(u) = 1 - t^2$:
  $$\frac{\mathrm{d}y}{\mathrm{d}x} = \frac{1}{2}(1 + t) + \frac{1}{2} x (1 - t^2)\, k(1 + 3\alpha x^2)$$

---

## 5. Inverted Dropout via Stateless Philox-2x32 (`kernels/elementwise.mojo`)

Standard CPU PRNGs are stateful (one thread updates a seed), which doesn't scale across thousands of parallel GPU threads. Storing `[B, T, 4C]` random floats for masks also wastes memory.

Instead, `_dropout_fwd_kernel` uses **Philox-2x32** (10 rounds): a pure function `(thread_idx, seed) -> u in [0, 1)`:
- Each element is dropped with probability $p$ (`mask = 0`), or kept and scaled by $\frac{1}{1 - p}$ so expected activation magnitude stays unchanged between train and eval (**inverted dropout**).
- Backward uses the saved binary `mask` (`Float32` `0.0` or `1.0`): $\mathrm{d}x = \mathrm{d}y \cdot \text{mask} / (1 - p)$.

---

## 6. Fused Softmax + Cross-Entropy (`kernels/loss.mojo`)

Suppose row $r$ (out of $N = B \cdot T$ tokens) predicts logits $z_r \in \mathbb{R}^V$, and the true next token is $y_r$.

- **Loss:**
  $$\mathcal{L}_r = -\log(p_{r, y_r}), \qquad \mathcal{L} = \frac{1}{N} \sum_{r=0}^{N-1} \mathcal{L}_r$$
- **Why Fusing Produces an Amazingly Simple Gradient:**
  Instead of computing `softmax -> log -> NLL` as three backward kernels (which would suffer `1 / p` catastrophic cancellation when `p ≈ 0`), differentiating $-\log(p_{r, y_r})$ directly with respect to logit $z_{r, v}$ gives:
  $$\frac{\partial \mathcal{L}_r}{\partial z_{r, v}} = p_{r, v} - \mathbb{1}[v = y_r]$$
  Dividing by $N$ (because the batch loss averages over $N$ tokens):
  $$\frac{\partial \mathcal{L}}{\partial z_{r, v}} = \frac{p_{r, v} - \mathbb{1}[v = y_r]}{N}$$

**Intuition check:**
- Suppose vocabulary has $V=3$ tokens, softmax outputs $[0.2, 0.7, 0.1]$, and the true token is index $1$.
- Gradient on logits (scaled by $N$) is $[+0.2, \mathbf{-0.3}, +0.1]$.
- Because gradient descent subtracts the gradient ($\theta - \eta g$), **the true token's logit goes UP** (proportional to $1 - 0.7 = 0.3$ remaining error), while **every wrong token's logit goes DOWN** (proportional to its predicted probability)!

---

**Next Lesson:** [04 — Training, Checkpointing, Evaluation & Sampling](04-training-sampling.md) → see how these gradients train a full network with AdamW, checkpoints, and KV-cached text generation!
