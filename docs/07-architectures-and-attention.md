# 07 — Attention Variants & Architecture Zoo (+ Metal GPU Benchmarks)

> **Goal of this lesson:** Understand *why* deep learning keeps inventing alternatives to standard Transformer attention and blocks — comparing KV-cache memory compression, $O(T)$ linear/SSM recurrences, CNNs, sparse MoE routing, and Diffusion Transformers — and see how all 9 architectures perform head-to-head on Apple Silicon Metal GPU.

---

## Quick Decision Cheat Sheet

| Attention Mechanism | Time / Token | KV Cache Size | Key Idea |
|---|---|---|---|
| **MHSA / Vanilla** (`attention.mojo`) | $O(T^2 d)$ | $2 H_q d_h$ | Full causal attention with separate Q/K/V heads |
| **GQA** (`attention_variants.mojo`) | $O(T^2 d)$ | $2 H_{kv} d_h$ | Share each KV head across $G = H_q / H_{kv}$ query heads |
| **Cross-Attention** | $O(T_q T_{kv} d)$ | Encoder static | Queries attend unmasked to a second context sequence |
| **Sparse Attention** | $O(T(W + T/S)d)$ | Window + strided | Attend only to local window $W$ + every $S$-th anchor |
| **Linear Attention** | $O(T d_h^2)$ | Constant $O(d_h^2)$ | Positive kernel feature map $\phi(q)\phi(k)^\top$ avoids $T \times T$ |
| **MLA (DeepSeek-V2)** | $O(T^2 d)$ | Single latent $d_c$ | Compress K/V into shared low-rank vector $c_{kv} = x W_{dkv}^\top$ |

---

## Part 1: Five Attention Variants (`src/nanogpt/kernels/attention_variants.mojo`)

Every variant includes custom Metal forward and exact analytical backward kernels verified against central finite differences in [test_attention_variants.mojo](../tests/test_attention_variants.mojo).

### 1. Grouped-Query Attention (GQA) — [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- **Why invent it?** Standard Multi-Head Attention gives every query head its own Key and Value head, making KV-cache memory bandwidth massive during decoding (Llama-2/3 use GQA!). Multi-Query Attention (`1` KV head) saves the most RAM but hurts quality; **GQA** meets cleanly in the middle with $H_{kv}$ KV heads shared across groups of $G = H_q / H_{kv}$ query heads.
- **Forward:** For query head $h$, let group index $g = \lfloor h / G \rfloor$:
  $$P_{b, h} = \text{CausalSoftmax}\!\left(\frac{Q_{b, h} K_{b, g}^\top}{\sqrt{d_h}}\right), \qquad O_{b, h} = P_{b, h} V_{b, g}$$
- **Backward key:** While $dQ_{b,h}$ has one slice per query head, **each group's `dK[b, g]` and `dV[b, g]` must sum (`+=`) gradients across all $G$ query heads sharing that KV head**.

### 2. Cross-Attention — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **Why invent it?** Encoder-decoder models (translation, Whisper, encoder-conditioned diffusion) need decoder queries of length $T_q$ to look anywhere inside an encoder/conditioning sequence of length $T_{kv}$.
- **Difference from Self-Attention:** $Q \in \mathbb{R}^{B \times H \times T_q \times d_h}$ comes from Stream A, while $K, V \in \mathbb{R}^{B \times H \times T_{kv} \times d_h}$ come from Stream B, and softmax over $T_{kv}$ is **unmasked** (`cross_attention_fwd`/`bwd`).

### 3. Sparse Attention (Local Window + Strided) — [arXiv:1904.10509](https://arxiv.org/abs/1904.10509)
- **Why invent it?** Paying for $T^2$ pairwise attention scores gets prohibitive for long documents, yet most relevant syntax is nearby while long-range context can pass through periodic summary landmarks.
- **Mask rule:** Query $i$ only attends to key $j \le i$ when:
  1. $i - j < W$ (**Local Window** of width $W$), **OR**
  2. $j \bmod S = 0$ (**Strided Global Anchor** every $S$ steps).
- **Backward key:** Zero gradients cleanly for all masked `(i, j)` cells in `sparse_attention_bwd`.

### 4. Linear Attention (ELU+1 Associative Kernel) — [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)
- **Why invent it?** Softmax couples $Q$ and $K$ nonlinearly before multiplying $V$, forcing $(Q K^\top) V$ order ($O(T^2)$). If instead we replace $\exp(q_i^\top k_j)$ with dot products of positive feature maps $\phi(q_i)^\top \phi(k_j)$ where $\phi(x) = \text{ELU}(x) + 1 > 0$, matrix multiplication becomes associative:
  $$\sum_{j \le t} (\phi(q_t)^\top \phi(k_j)) v_j^\top = \phi(q_t)^\top \underbrace{\left(\sum_{j \le t} \phi(k_j) v_j^\top\right)}_{S_t \in \mathbb{R}^{d_h \times d_h}}$$
- **Recurrence ($O(T d_h^2)$):**
  $$S_t = S_{t-1} + \phi(k_t) v_t^\top, \qquad z_t = z_{t-1} + \phi(k_t), \qquad o_t = \frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t + \epsilon}$$
- **Backward key:** `linear_attention_bwd` scans backward $t = T-1 \dots 0$ accumulating running gradient state `dS_t` and `dz_t` to differentiate $\phi(q_t), \phi(k_t), v_t$.

### 5. Multi-Head Latent Attention (MLA) — [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- **Why invent it?** DeepSeek-V2 discovered an even stronger KV compression trick than GQA: project tokens down into a single tiny shared latent vector $c_{kv} = x W_{dkv}^\top \in \mathbb{R}^{B \times T \times d_c}$ ($d_c \ll H d_h$), store **only $c_{kv}$** in cache, and reconstruct per-head $K = c_{kv} W_{uk}^\top$ and $V = c_{kv} W_{uv}^\top$ on the fly (`mla_fwd`/`bwd`).

---

## Part 2: Seven Additional Neural Architectures (`src/nanogpt/architectures/`)

*(Basic Transformer is in [model.mojo](../src/nanogpt/model.mojo) and Vision Transformer is in [vit.mojo](../src/nanogpt/vit.mojo).)*

### 1. MLP-Mixer (`mlp_mixer.mojo`) — [arXiv:2105.01601](https://arxiv.org/abs/2105.01601)
- **Core Idea:** Can a vision network work with **zero convolutions and zero attention**? MLP-Mixer splits images into `N` patches (`4×4`) and alternates two orthogonal pure-MLP passes:
  ```text
  x [B, N, C] --transpose--> [B, C, N] --Token MLP--> [B, C, N] --transpose--> [B, N, C] (mixes locations!)
                                                                                 |
                                                            Channel MLP ---------+ (mixes RGB features!)
  ```
- Global average pooling across patches + linear head classifies CIFAR-10 images fastest among all our vision models.
- **Try it:** `pixi run mojo -I src src/nanogpt/cli.mojo train --arch mixer --data-dir data/cifar10`

### 2. Elman RNN & 3. LSTM (`rnn_lstm.mojo`) — [arXiv:1506.00019](https://arxiv.org/abs/1506.00019), [Hochreiter & Schmidhuber 1997](https://www.bioinf.jku.at/publications/older/2604.pdf)
- **Why start with RNN/LSTM?** Before Transformers, sequence models maintained a fixed-size hidden memory vector $h_t$ updated step by step.
  - **RNN (`RNNLM`):** $h_t = \tanh(x_t W_{ih}^\top + h_{t-1} W_{hh}^\top + b_h)$. Simple, $O(1)$ decoding memory, *but* repeated multiplication by $\tanh'$ causes vanishing gradients across long contexts.
  - **LSTM (`LSTMLM`):** Adds an additive **cell state highway** $c_t$ protected by 4 learned gates `(i, f, g, o)`:
    $$c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t)$$
    When forget gate $f_t \approx 1$, gradients flow backward across many steps cleanly without shrinking!
- **Metal Design:** Exact Backpropagation Through Time (BPTT) kernels unroll $t = T-1 \dots 0$, saving forward `(h, c, gates)` states cleanly on GPU.
- **Try it:** `cli.mojo train --arch rnn` or `--arch lstm`.

### 4. Residual Networks — ResNet (`resnet.mojo`) — [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- **Core Idea:** Convolutional neural networks learn spatial features locally via sliding `3×3` filters; adding **identity skip connections** (`out = ReLU(x + Conv2(Norm(ReLU(Conv1(x)))))`) lets gradients bypass convolutional blocks cleanly.
- **How 2D Convolution Runs on Metal (`im2col_3x3` / `col2im_3x3`):** Instead of writing slow nested convolution loops, `im2col_3x3` unrolls every `3×3` pixel patch into rows of a `[B*H*W, 9*C]` matrix so the actual convolution runs as our blazing `matmul_nt` GEMM kernel! Backward runs `matmul_nn` + `col2im_3x3`.
- **Try it:** `cli.mojo train --arch resnet --data-dir data/cifar10`.

### 5. Diffusion Transformer — DiT (`dit.mojo`) — [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
- **Core Idea:** Modern image generators (Stable Diffusion 3, Sora) replace U-Nets with Transformers operating on image patches, trained to **predict the Gaussian noise $\epsilon$ added to a clean image**:
  $$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \mathcal{L} = \frac{1}{N} \|\hat{\epsilon}_\theta(x_t, t, y) - \epsilon\|_2^2$$
- **AdaLN-Zero Conditioning:** How do we tell every block the current noise level $t$ and class label $y$?
  - Sinusoidal `t` embedding + `y` class embedding $\to$ conditioning vector $c$.
  - Inside every block, `SiLU(c) -> Linear` outputs 6 scalars per channel: $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$.
  - LayerNorm becomes adaptive: $\text{LN}(x) \odot (1 + \gamma) + \beta$, and each residual branch is gated by $\alpha$ (initialized so the block initially behaves near identity!).
- **Backward (`patchify_bwd`):** Projects patch predictions back to `[B, 32, 32, 3]` image space (`unpatchify`), computes exact MSE loss gradients, and backpropagates cleanly into the AdaLN conditioning weights (`ada_w`).
- **Try it:** `cli.mojo train --arch dit --data-dir data/cifar10`.

### 6. Sparse Mixture-of-Experts — MoE (`moe.mojo`) — [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
- **Core Idea:** Scale parameter capacity without scaling compute proportionally by replacing each dense MLP with $E$ parallel Expert MLPs (`E = 4`), activating only the Top-$k$ (`k = 2`) experts per token:
  ```text
  x_norm --+--> Gate Router (x @ gate_w^T) --> Top-k indices & softmax weights w[k]
           |                                                  |
           +--> E Expert MLPs (exp_fc -> GELU -> exp_proj) ---+--> Weighted Sum -> out
  ```
- **Why the Auxiliary Load-Balancing Loss Matters:** Without regularization, the router collapses into sending 100% of tokens to Expert 0 (starving Experts 1..3). We add the Switch Transformer loss:
  $$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{e=0}^{E-1} f_e \cdot P_e$$
  where $f_e$ is the actual fraction of routed slots sent to expert $e$ and $P_e$ is the mean router softmax probability, differentiating $\mathcal{L}_{\text{aux}}$ cleanly back into `gate_w`!
- **Try it:** `cli.mojo train --arch moe --n-experts 4 --top-k 2`.

### 7. Mamba — Selective State Space Model (`mamba.mojo`) — [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- **Core Idea:** Achieve **both** Transformer-level quality and **$O(T)$ linear sequence scaling** by making continuous State Space Model (SSM) parameters input-dependent ("selective"): so Mamba can decide *on the fly* what each token should remember or forget!
- **Step-by-Step Mamba Block Dataflow:**
  1. **Expand & Split:** Input projects to $2D$ channels (`D = expand * C`), splitting into signal path `x` and gate path `z`.
  2. **Local Context:** Causal 1D depthwise convolution (`d_conv = 4`) + SiLU gives $x_{\text{conv}}$ short local context.
  3. **Input-Dependent Parameters:** Linear projection from $x_{\text{conv}}$ dynamically generates time-step $\Delta_t = \text{softplus}(\cdot)$ (how fast state updates), $B_t$ (input write weight), and $C_t$ (output read weight).
  4. **Selective SSM Scan:** With learned decay $A = -\exp(A_{\log}) < 0$:
     $$h_t = \exp(\Delta_t A) \odot h_{t-1} + \Delta_t B_t x_{\text{conv}, t}, \qquad y_t = C_t^\top h_t + D_{\text{skip}} x_{\text{conv}, t}$$
  5. **Gated Output:** $y_{\text{gated}} = y \odot \text{SiLU}(z)$ $\to$ output projection + residual.
- **Metal Backward (`_mamba_ssm_bwd_kernel`):** Reverse scan BPTT over $t = T-1 \dots 0$ across parallel `(b, d)` threads computes analytical gradients for `A_log`, `D_skip`, `dt_proj`, `x_proj`, `conv_w`, and `in_proj`.
- **Try it:** `cli.mojo train --arch mamba --d-state 16 --d-conv 4 --expand 2`.

---

## Part 3: Live Apple Silicon Metal GPU Benchmarks

Measured on Metal GPU via `cli.mojo bench --arch all --iters 100` (after 3 warmup steps, synchronized per step). Reproduce locally after preparing datasets:

```bash
pixi run mojo -I src src/nanogpt/cli.mojo bench --arch all --iters 100
```

### Language Models — TinyShakespeare (`B=8, T=64, C=64, L=2, steps=100`)

| Architecture | Complexity | Init Loss | Final Loss (100 steps) | ms / step | Throughput |
|---|---|---:|---:|---:|---:|
| **Mamba (SSM)** | $O(T)$ | 4.2124 | **2.3707** | **8.34 ms** | **61,377 tok/s** |
| **GPT (Transformer)** | $O(T^2)$ | 4.1852 | 2.6068 | 9.46 ms | 54,103 tok/s |
| **MoE (E=4, K=2)** | $O(T^2)$ + sparse E | 4.2241 | 2.6097 | 16.27 ms | 31,461 tok/s |
| **RNN** | $O(T)$ sequential | 4.1734 | 2.8520 | 20.49 ms | 24,985 tok/s |
| **LSTM** | $O(T)$ sequential | 4.1745 | 3.0648 | 26.74 ms | 19,144 tok/s |

```mermaid
xychart-beta
    title "Language Model Metal GPU Throughput (tok/s)"
    x-axis ["Mamba", "GPT", "MoE", "RNN", "LSTM"]
    y-axis "Tokens / sec" 0 --> 65000
    bar [61377, 54103, 31461, 24985, 19144]
```

### Vision Models — CIFAR-10 (`32×32×3, B=16, steps=100`)

| Architecture | Mixing Mechanism | Loss Metric | Init Loss | Final Loss | ms / step | Throughput |
|---|---|---|---:|---:|---:|---:|
| **MLP-Mixer** | Patch + Channel MLPs | 10-class CE | 2.3359 | **2.0497** | **10.40 ms** | **1,539 img/s** |
| **ViT** | Patch + Self-Attention | 10-class CE | 2.3550 | 2.2858 | 13.59 ms | 1,177 img/s |
| **DiT** | AdaLN-Zero Attention | Noise MSE | 0.3308 | 0.3339 | 16.03 ms | 998 img/s |
| **ResNet** | `im2col` 3×3 Convs | 10-class CE | 2.4146 | 2.1922 | 61.87 ms | 259 img/s |

```mermaid
xychart-beta
    title "Vision Model Metal GPU Throughput (img/s)"
    x-axis ["MLP-Mixer", "ViT", "DiT", "ResNet"]
    y-axis "Images / sec" 0 --> 1700
    bar [1539, 1177, 998, 259]
```

### What Do These Numbers Teach Us?
1. **Why Mamba beat GPT cleanly here:** Eliminating $T \times T$ score matrices keeps computation linear while one $(b, d)$ scan runs tightly inside Metal thread registers (`stack_allocation`), giving both highest speed (`61.4k tok/s`) and lowest 100-step loss (`2.3707`).
2. **Why RNN/LSTM trail Transformer & Mamba:** Even though recurrent complexity is $O(T)$, `RNNLM`/`LSTMLM` step backward one `t` kernel launch at a time across `T=64`, adding GPU dispatch latency compared to `GPT`'s parallel matrix ops or `Mamba`'s fused scan kernel.
3. **Why patch models (`MLP-Mixer`, `ViT`) crush `ResNet` at $32\times 32$:** Reducing spatial resolution `4×4 -> 64 tokens` shrinks every intermediate buffer by `16×`, whereas `ResNet`'s `3×3 im2col` processes all `1,024` spatial pixels at full resolution.
