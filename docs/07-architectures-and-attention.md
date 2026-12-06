# 07 — Architectures & Attention Variants

This guide explains all **Attention Variants** and **Neural Network Architectures** implemented in pure Mojo on Apple Silicon Metal GPU.

---

## Part 1: Attention Variants (`src/nanogpt/kernels/attention_variants.mojo`)

All attention variants implement both **forward** and **exact analytical backward** Metal GPU kernels, verified against finite-difference gradient checks in `tests/test_attention_variants.mojo`.

*(Vanilla Self-Attention and Multi-Head Self-Attention are already implemented in `src/nanogpt/kernels/attention.mojo` and `src/nanogpt/model.mojo`.)*

### 1. Grouped-Query Attention (GQA) — [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- **Why**: Multi-Head Attention (MHA) stores $H_q$ separate Key/Value heads in the KV cache, which bottlenecks autoregressive decoding bandwidth. Multi-Query Attention (MQA) shares 1 KV head across all query heads. **GQA** interpolates between them with $H_{kv}$ KV heads ($H_q$ divisible by $H_{kv}$), where each group of $G = H_q / H_{kv}$ query heads shares one KV head.
- **Forward**:
  - Query $Q \in \mathbb{R}^{B \times H_q \times T \times d_h}$, Keys/Values $K, V \in \mathbb{R}^{B \times H_{kv} \times T \times d_h}$.
  - For query head $h \in [0, H_q)$, let $g = \lfloor h / G \rfloor$.
  - $P_{b,h} = \text{CausalSoftmax}\left(\frac{Q_{b,h} K_{b,g}^T}{\sqrt{d_h}}\right)$, $O_{b,h} = P_{b,h} V_{b,g}$.
- **Backward**:
  - $dQ_{b,h}$ is computed per query head; $dK_{b,g}, dV_{b,g}$ sum gradients across all $G$ query heads in group $g$.
- **Kernels**: `gqa_fwd`, `gqa_bwd`.

### 2. Cross-Attention — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **Why**: Allows decoder queries of length $T_q$ to attend over encoder/context keys and values of length $T_{kv}$ without a causal mask.
- **Forward**:
  - $Q \in \mathbb{R}^{B \times H \times T_q \times d_h}$, $K, V \in \mathbb{R}^{B \times H \times T_{kv} \times d_h}$.
  - $P = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_h}}\right)$ (full unmasked softmax over $T_{kv}$), $O = P V$.
- **Backward**:
  - Standard unmasked softmax Jacobian + batched matmuls for $dQ, dK, dV$.
- **Kernels**: `cross_attention_fwd`, `cross_attention_bwd`.

### 3. Sparse Attention (Strided + Local Window) — [arXiv:1904.10509](https://arxiv.org/abs/1904.10509)
- **Why**: Reduces $O(T^2)$ attention complexity by restricting each query position $i$ to attend only to:
  1. **Local window**: $0 \le i - j < W$, or
  2. **Strided positions**: $j \le i$ and $j \equiv 0 \pmod{S}$.
- **Forward & Backward**:
  - Applies the causal sparse mask (`-inf` outside local window $\cup$ strided positions) before softmax, and zeros gradients on masked entries in backward.
- **Kernels**: `sparse_attention_fwd`, `sparse_attention_bwd`.

### 4. Linear Attention (ELU+1 Kernel Feature Map) — [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)
- **Why**: Replaces $\exp(q_i^T k_j)$ with a separable kernel $\phi(q_i)^T \phi(k_j)$ where $\phi(x) = \text{ELU}(x) + 1 > 0$. Using associativity, causal attention becomes a linear-time $O(T d_h^2)$ prefix-sum recurrence:
  $$S_t = S_{t-1} + \phi(k_t) v_t^T, \qquad z_t = z_{t-1} + \phi(k_t), \qquad o_t = \frac{\phi(q_t)^T S_t}{\phi(q_t)^T z_t + \epsilon}$$
- **Backward**:
  - Reverse scan over $t = T-1 \dots 0$ propagating $dS_t$ and $dz_t$ back through $\phi'(q_t), \phi'(k_t), v_t$.
- **Kernels**: `linear_attention_fwd`, `linear_attention_bwd`.

### 5. Multi-Head Latent Attention (MLA) — [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- **Why**: DeepSeek-V2's attention mechanism compresses KV representations into a low-rank latent vector $c_{kv} = x W_{dkv} \in \mathbb{R}^{B \times T \times d_c}$ ($d_c \ll H \cdot d_h$), dramatically shrinking the KV cache while up-projecting $K = c_{kv} W_{uk}^T$ and $V = c_{kv} W_{uv}^T$ during attention.
- **Forward & Backward**:
  - Compresses input $x \to c_{kv}$, up-projects $K, V$ per head, runs causal scaled dot-product attention with $Q$, and backpropagates through $W_{uk}, W_{uv}, W_{dkv}, W_q, W_o$.
- **Kernels**: `mla_fwd`, `mla_bwd`.

---

## Part 2: Architectures (`src/nanogpt/architectures/`)

*(Basic Transformer is in `src/nanogpt/model.mojo` / `train.mojo`, and Vision Transformer is in `src/nanogpt/vit.mojo` / `train_vit.mojo`.)*

### 1. MLP-Mixer (`src/nanogpt/architectures/mlp_mixer.mojo`) — [arXiv:2105.01601](https://arxiv.org/abs/2105.01601)
- **Core Idea**: Pure-MLP vision architecture with no convolutions and no self-attention. Splits images into $N$ patches, projects to $C$ channels, and alternates:
  - **Token-Mixing MLP**: mixes across the $N$ patch tokens (per channel, via Metal transpose + `Linear -> GELU -> Linear`).
  - **Channel-Mixing MLP**: mixes across the $C$ channels (per token, via `Linear -> GELU -> Linear`).
- **Pooling & Head**: Global average pooling across patches followed by a classification head + cross-entropy loss.

### 2. Recurrent Neural Network (RNN) & 3. LSTM (`src/nanogpt/architectures/rnn_lstm.mojo`) — [arXiv:1506.00019](https://arxiv.org/abs/1506.00019), [Hochreiter & Schmidhuber 1997](https://www.bioinf.jku.at/publications/older/2604.pdf)
- **Elman RNN (`RNNLM`)**:
  - $h_t = \tanh(x_t W_{ih}^T + h_{t-1} W_{hh}^T + b_h)$
  - Exact Backpropagation Through Time (BPTT) unrolling $t = T-1 \dots 0$ on Metal GPU.
- **LSTM (`LSTMLM`)**:
  - Computes 4 gates $(i, f, g, o)$ simultaneously per step:
    $$c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t)$$
  - Exact BPTT reverse scan propagating $(dh_t, dc_t)$ back through all 4 gate pre-activations.

### 4. Residual Networks (ResNet) (`src/nanogpt/architectures/resnet.mojo`) — [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- **Core Idea**: Deep convolutional network with identity skip connections (`out = ReLU(x + F(x))`) to prevent vanishing gradients.
- **Metal Implementation**:
  - Custom `im2col_3x3` and `col2im_3x3` Metal kernels transform 2D `3x3` convolutions (padding=1, stride=1 or stride=2) into batched GEMMs (`matmul_nt` / `matmul_nn` / `matmul_tn`).
  - Includes BatchNorm-free residual blocks (`Conv3x3 -> GroupNorm/LayerNorm -> ReLU -> Conv3x3 -> Norm + Skip`) + Global Average Pooling + Classifier.

### 5. Diffusion Transformer (DiT) (`src/nanogpt/architectures/dit.mojo`) — [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
- **Core Idea**: Replaces U-Net with a Transformer operating on image patches, conditioned on diffusion timestep $t$ and class label $y$ via **AdaLN-Zero** (Adaptive LayerNorm with zero-initialized residual gates).
- **Conditioning & Block**:
  - Sinusoidal timestep embedding + MLP + class embedding $\to$ conditioning vector $c$.
  - $c \to \text{SiLU} \to \text{Linear}$ produces 6 modulation vectors per block: $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$.
  - LayerNorm outputs are modulated as $\text{LN}(x) \odot (1 + \gamma) + \beta$, and residual branches are scaled by $\alpha$.
  - Trained with MSE noise-prediction loss $\mathcal{L} = \frac{1}{N} \|\hat{\epsilon}_\theta(x_t, t, y) - \epsilon\|_2^2$.

### 6. Mixture-of-Experts (MoE) (`src/nanogpt/architectures/moe.mojo`) — [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
- **Core Idea**: Replaces each dense FFN with $E$ expert MLPs and a learned router `gate_w[E, C]` that routes each token to its Top-$k$ experts.
- **Routing & Load Balancing**:
  - Top-$k$ logits are softmax-normalized to produce routing weights $w_{n, j}$.
  - **Switch Transformer Load-Balancing Auxiliary Loss**:
    $$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{e=0}^{E-1} f_e \cdot P_e$$
    where $f_e$ is the fraction of routed slots assigned to expert $e$ and $P_e$ is the mean router probability for expert $e$.
  - Exact backward pass propagates gradients through both the Top-$k$ expert combination and $\mathcal{L}_{\text{aux}}$ into `gate_w`.

### 7. Mamba (Selective State Space Model) (`src/nanogpt/architectures/mamba.mojo`) — [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- **Core Idea**: Linear-time $O(T)$ sequence model that replaces attention with an input-dependent (selective) continuous-time state space model.
- **Block Dataflow**:
  1. Input projection splits into $(x, z)$, each of width $D = \text{expand} \cdot C$.
  2. Causal 1D depthwise convolution (`d_conv`) + SiLU $\to x_{\text{conv}}$.
  3. Selective projections produce input-dependent $\Delta_t = \text{softplus}(\text{Linear}(x_{\text{conv}}))$, $B_t$, and $C_t$.
  4. Selective SSM scan per $(b, d)$:
     $$A = -\exp(A_{\log}), \qquad h_t = \exp(\Delta_t A) \odot h_{t-1} + \Delta_t B_t x_{\text{conv}, t}, \qquad y_t = C_t^T h_t + D_{\text{skip}} x_{\text{conv}, t}$$
  5. Gated output $y_{\text{gated}} = y \odot \text{SiLU}(z) \to \text{Linear} + \text{Residual}$.
- **Backward**: Exact reverse scan BPTT over $t = T-1 \dots 0$ on Metal GPU, computing analytical gradients for $A_{\log}, D_{\text{skip}}, \Delta_t, B_t, C_t, x_{\text{conv}}$, and the causal 1D convolution.

---

## Part 3: Training & Metal GPU Benchmark Results

All benchmarks below were measured on Apple Silicon Metal GPU (`--arch all --iters 100`, after 3 warmup steps, synchronized per step). Re-run anytime after dataset prep with:

```bash
pixi run mojo -I src src/nanogpt/cli.mojo bench --arch all --iters 100
```

### Language Models — TinyShakespeare (`B=8, T=64, C=64, L=2, steps=100`)

| Architecture | Init Loss | Final Loss | ms / step | Throughput |
|---|---:|---:|---:|---:|
| **Mamba (SSM)** | 4.2124 | 2.3707 | 8.34 ms | 61,377 tok/s |
| **GPT (Transformer)** | 4.1852 | 2.6068 | 9.46 ms | 54,103 tok/s |
| **MoE (E=4, K=2)** | 4.2241 | 2.6097 | 16.27 ms | 31,461 tok/s |
| **RNN** | 4.1734 | 2.8520 | 20.49 ms | 24,985 tok/s |
| **LSTM** | 4.1745 | 3.0648 | 26.74 ms | 19,144 tok/s |

```mermaid
xychart-beta
    title "Language Model Metal GPU Throughput (tok/s)"
    x-axis ["Mamba", "GPT", "MoE", "RNN", "LSTM"]
    y-axis "Tokens / sec" 0 --> 65000
    bar [61377, 54103, 31461, 24985, 19144]
```

### Vision Models — CIFAR-10 (`32x32x3, B=16, steps=100`)

| Architecture | Loss Metric | Init Loss | Final Loss | ms / step | Throughput |
|---|---|---:|---:|---:|---:|
| **MLP-Mixer** | 10-class CE | 2.3359 | 2.0497 | 10.40 ms | 1,539 img/s |
| **ViT** | 10-class CE | 2.3550 | 2.2858 | 13.59 ms | 1,177 img/s |
| **DiT** | Noise MSE | 0.3308 | 0.3339 | 16.03 ms | 998 img/s |
| **ResNet** | 10-class CE | 2.4146 | 2.1922 | 61.87 ms | 259 img/s |

```mermaid
xychart-beta
    title "Vision Model Metal GPU Throughput (img/s)"
    x-axis ["MLP-Mixer", "ViT", "DiT", "ResNet"]
    y-axis "Images / sec" 0 --> 1700
    bar [1539, 1177, 998, 259]
```
