# 03 — Forward & Backward Math Reference

Every gradient in `src/nanogpt/model.mojo` and `src/nanogpt/kernels/` is written explicitly. This guide documents the exact equations implemented.

## 1. Linear Layer (`matmul_nt` + `add_bias_fwd`)

Weights are stored as $W \in \mathbb{R}^{N \times K}$ (`out_features × in_features`) and inputs as $X \in \mathbb{R}^{M \times K}$.

- **Forward**:
  $$Y = X W^\top + b \quad (\text{via } \texttt{matmul\_nt})$$
- **Backward** (given $\mathrm{d}Y \in \mathbb{R}^{M \times N}$):
  $$\mathrm{d}X = \mathrm{d}Y \, W \quad (\text{via } \texttt{matmul\_nn})$$
  $$\mathrm{d}W \mathrel{+}= \mathrm{d}Y^\top X \quad (\text{via } \texttt{matmul\_tn(..., accumulate=True)})$$
  $$\mathrm{d}b_j \mathrel{+}= \sum_{i=0}^{M-1} \mathrm{d}Y_{i,j} \quad (\text{via } \texttt{add\_bias\_bwd})$$

## 2. LayerNorm (`kernels/layernorm.mojo`)

For each row $x \in \mathbb{R}^C$ with scale $\gamma$ (`weight`) and shift $\beta$ (`bias`):

- **Forward**:
  $$\mu = \frac{1}{C}\sum_c x_c, \quad \sigma^2 = \frac{1}{C}\sum_c (x_c - \mu)^2, \quad r = \frac{1}{\sqrt{\sigma^2 + \epsilon}}$$
  $$\hat{x}_c = (x_c - \mu)\, r, \quad y_c = \hat{x}_c \gamma_c + \beta_c$$
- **Backward** (given $\mathrm{d}y$):
  Let $\mathrm{d}\hat{x}_c = \mathrm{d}y_c \gamma_c$. Because $\mu$ and $r$ depend on all $x_c$:
  $$\mathrm{d}x_c = r \left( \mathrm{d}\hat{x}_c - \frac{1}{C}\sum_j \mathrm{d}\hat{x}_j - \hat{x}_c \cdot \frac{1}{C}\sum_j \mathrm{d}\hat{x}_j \hat{x}_j \right)$$
  $$\mathrm{d}\gamma_c \mathrel{+}= \sum_{\text{rows}} \mathrm{d}y_c \hat{x}_c, \quad \mathrm{d}\beta_c \mathrel{+}= \sum_{\text{rows}} \mathrm{d}y_c$$

## 3. Causal Scaled Softmax (`kernels/attention.mojo`)

For query row $i \in [0, T)$ and key column $j \in [0, T)$ with scale $s = 1/\sqrt{d_h}$:

- **Forward**:
  $$p_{i,j} = \begin{cases} \dfrac{\exp(a_{i,j} s - m_i)}{\sum_{k \le i} \exp(a_{i,k} s - m_i)} & j \le i \\ 0 & j > i \end{cases}$$
- **Backward** (given $\mathrm{d}p$):
  Let $\text{dot}_i = \sum_{k \le i} p_{i,k} \, \mathrm{d}p_{i,k}$. Then:
  $$\mathrm{d}a_{i,j} = \begin{cases} p_{i,j}\, (\mathrm{d}p_{i,j} - \text{dot}_i)\, s & j \le i \\ 0 & j > i \end{cases}$$

## 4. GELU Activation (`kernels/elementwise.mojo`)

GPT-2 uses the tanh approximation of GELU with $k = \sqrt{2/\pi}$ and $\alpha = 0.044715$:

- **Forward**:
  $$u = k(x + \alpha x^3), \quad t = \tanh(u), \quad y = \frac{1}{2} x (1 + t)$$
- **Backward**:
  $$\frac{\mathrm{d}y}{\mathrm{d}x} = \frac{1}{2}(1 + t) + \frac{1}{2} x (1 - t^2)\, k(1 + 3\alpha x^2)$$

## 5. Inverted Dropout via Philox-2x32 (`kernels/elementwise.mojo`)

Each element index `idx` runs 10 rounds of Philox-2x32 with `(ctr0=idx, ctr1=seed>>32, key=seed&0xffffffff)` to produce $u \in [0, 1)$:
- If $u \ge p$: `mask[idx] = 1`, `out[idx] = x[idx] / (1 - p)`.
- Else: `mask[idx] = 0`, `out[idx] = 0`.
- Backward reuses the saved `mask`: `dx[idx] = dout[idx] * mask[idx] / (1 - p)`.

## 6. Fused Softmax + Cross-Entropy (`kernels/loss.mojo`)

For $N = B \cdot T$ token positions and target $y_r \in [0, V)$:
$$p_{r,v} = \text{softmax}(z_r)_v, \quad \mathcal{L} = -\frac{1}{N} \sum_{r=0}^{N-1} \log(p_{r, y_r}), \quad \frac{\partial \mathcal{L}}{\partial z_{r,v}} = \frac{p_{r,v} - \mathbb{1}[v = y_r]}{N}$$
