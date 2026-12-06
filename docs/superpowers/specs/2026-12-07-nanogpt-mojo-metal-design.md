# nanoGPT in Pure Mojo with Apple Silicon Metal GPU Kernels — Design

## 1. Intent & Why
Rewrite [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) from scratch in **Mojo** using **Apple Silicon Metal GPU kernels**, and document every layer, kernel, and mathematical step so the repository serves as a clear, self-contained educational guide to both GPT-2 / nanoGPT and Mojo GPU programming.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Full single-GPU nanoGPT parity** in pure Mojo:
  - **Model (`model.mojo`)**: Token + positional embeddings, dropout (via counter-based Philox GPU PRNG), pre-norm Transformer blocks (`LayerNorm` -> `CausalSelfAttention` with dropout -> residual, `LayerNorm` -> `MLP` with GELU + dropout -> residual), final `LayerNorm`, LM head with weight tying (`wte.weight` shared with `lm_head`).
  - **Training (`train.mojo`)**: Mini-batch sampling from `train.bin` / `val.bin`, cross-entropy loss, explicit backward pass, gradient accumulation, global-norm gradient clipping, `AdamW` optimizer with cosine learning-rate decay + linear warmup, validation loss evaluation, and binary checkpointing.
  - **Sampling (`sample.mojo`)**: Autoregressive text generation from a prompt with `temperature` and `top_k` sampling, supporting pure-Mojo text tokenization for `shakespeare_char` and token-ID input/output (paired with an offline `scripts/tokenize.py` `tiktoken` helper) for exported HuggingFace GPT-2 weights.
  - **Benchmarking (`bench.mojo`)**: Iteration timing and token/sec throughput measurement on Metal GPU.
- **Custom Mojo Metal GPU kernels**:
  - Execute forward, backward, and optimizer operations on the Apple Silicon GPU via Mojo's `DeviceContext`, `enqueue_function`, and `LayoutTensor`.
- **Correctness-first verification**:
  - CPU reference implementations and unit tests for every kernel and layer (forward + backward parity checks against CPU / finite differences), plus an end-to-end "overfit one batch" sanity test.
- **Offline data & weight prep**:
  - Python prep scripts (`data/shakespeare_char/prepare.py`, `data/gpt2/prepare.py`, `scripts/export_gpt2.py`) that produce simple binary files (`train.bin`, `val.bin`, `gpt2_*.bin`) so Mojo training and inference have zero runtime Python dependencies.
- **Explanatory documentation**:
  - Top-level `README.md` (architecture, toolchain setup, quickstart, file map).
  - `docs/` walkthrough chapters explaining the GPT architecture, Metal GPU memory/thread model, forward/backward calculus, and training loop.
  - Thorough inline docstrings and shape/math comments across all `.mojo` files.

### Non-Goals
- **Training `124M`+ GPT-2 from scratch in v1**: Training targets smaller models (like `shakespeare_char` and custom configs that fit comfortably in Apple Silicon unified memory with static `float32` activations). Exported `124M`+ HuggingFace weights are supported for **inference and benchmarking** without requiring FlashAttention or activation checkpointing.
- **Pure-Mojo GPT-2 regex BPE tokenizer**: `shakespeare_char` uses pure-Mojo char-level encoding/decoding, while GPT-2 BPE prompts/outputs use an offline Python `tiktoken` helper (`scripts/tokenize.py`) so Mojo stays focused on GPT and GPU kernels.
- **Multi-GPU Distributed Data Parallel (DDP)**: Apple Silicon has a single integrated GPU; PyTorch/NCCL DDP is out of scope.
- **FP16 / BF16 mixed-precision training in v1**: Use `DType.float32` throughout for numerical clarity and stability; reduced precision can be added later.
- **Wrapping PyTorch or `max.graph` / `max.nn`**: Core model, training, and math ops must be written in pure Mojo.

### Anti-Goals
- Hiding tensor shapes, gradients, or GPU thread indexing behind opaque framework abstractions.
- Shipping unverified GPU kernels without CPU reference parity tests.

## 3. Constraints & Environment
- **Hardware / OS**: Apple Silicon (`arm64`) running macOS 27.2.1 (meets macOS 15+ requirement for Mojo Metal GPU support).
- **Toolchain prerequisites** (must be configured in Phase 1 before any model code):
  1. `pixi` + `mojo` (from `https://conda.modular.com/max/` and `conda-forge`) — not yet installed on this machine.
  2. Active Xcode developer directory — `/Applications/Xcode.app` is installed, but `xcode-select` currently points to `/Library/Developer/CommandLineTools`, which lacks the `metal` compiler. Must be switched to `/Applications/Xcode.app/Contents/Developer` (or `DEVELOPER_DIR` configured) and verified with `has_accelerator()` + a smoke-test Metal kernel.
- **Runtime isolation**: Training (`train.mojo`) and inference (`sample.mojo`) must run purely in Mojo without calling Python at runtime.

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. Pure Mojo (CPU + SIMD)** | Explicit forward/backward in Mojo using CPU `vectorize` & `parallelize`. | Simplest to read and debug; fast enough for TinyShakespeare, but slow for larger GPT-2 models and doesn't teach GPU kernels. | Not selected |
| **2. Pure Mojo + Apple Silicon Metal GPU Kernels** | Explicit forward/backward in Mojo with custom Metal GPU kernels (`DeviceContext`, `enqueue_function`, threadgroup tiling). | Harder to write & debug (requires tiling, barriers, Xcode Metal SDK), but teaches real GPU programming and unlocks Apple Silicon GPU throughput. | **Selected by user** |
| **3. MAX Graph / PyTorch-wrapped Mojo** | Use `max.graph` / `max.nn` or Python-interop PyTorch. | Fast to assemble, but hides the math and implementation inside black-box framework ops—defeating the educational rewrite goal. | Rejected |

## 5. Architecture & Design

### 5.1 Repository Layout
```text
nanogpt/
├── pixi.toml                   # Pixi workspace & Mojo dependency config
├── README.md                   # Project overview, setup, quickstart, architecture map
├── docs/
│   ├── 01-architecture.md      # GPT-2 / nanoGPT architecture & tensor flow
│   ├── 02-metal-gpu-mojo.md    # Apple Silicon Metal, DeviceContext, threads & tiling
│   ├── 03-forward-backward.md  # Explicit calculus for Attention, LayerNorm, GELU, Loss
│   └── 04-training-sampling.md # AdamW, cosine LR, checkpointing, top-k sampling
├── data/
│   ├── shakespeare_char/       # prepare.py -> train.bin, val.bin, meta.json
│   └── gpt2/                   # prepare.py (tiktoken BPE) -> train.bin, val.bin
├── scripts/
│   ├── export_gpt2.py          # Export HF GPT-2 weights to nanogpt binary format
│   └── tokenize.py             # Offline tiktoken BPE encode/decode helper for GPT-2 prompts
├── src/
│   └── nanogpt/
│       ├── __init__.mojo
│       ├── config.mojo         # GPTConfig & TrainConfig structs
│       ├── tensor.mojo         # GpuTensor: DeviceBuffer wrapper, host<->device sync, shapes
│       ├── kernels/
│       │   ├── matmul.mojo     # Tiled Metal matmul (NN, NT, TN variants)
│       │   ├── elementwise.mojo# Add, scale, residual, GELU fwd/bwd, Philox dropout fwd/bwd
│       │   ├── layernorm.mojo  # Row-wise LayerNorm fwd/bwd
│       │   ├── attention.mojo  # Causal mask, scaled softmax fwd/bwd
│       │   ├── embedding.mojo  # Token/pos embedding fwd/bwd
│       │   ├── loss.mojo       # Cross-entropy fwd + fused softmax-CE bwd
│       │   └── optimizer.mojo  # AdamW kernel & grad-norm squared reduction
│       ├── model.mojo          # GPT model weights, activations cache, forward() & backward()
│       ├── data.mojo           # Binary dataset loader (mmap/file read -> batch tensors)
│       ├── checkpoint.mojo     # Binary save/load for weights + optimizer + step
│       ├── train.mojo          # Training CLI entrypoint
│       ├── sample.mojo         # Inference CLI entrypoint
│       └── bench.mojo          # Benchmark CLI entrypoint
└── tests/
    ├── test_kernels.mojo       # GPU vs CPU reference parity for all kernels
    ├── test_model.mojo         # Forward/backward numerical checks & single-batch overfit
    └── test_sampling.mojo      # Deterministic sampling & checkpoint round-trip
```

### 5.2 Core Design Choices
1. **Explicit Forward & Backward Passes (no dynamic autograd tape)**:
   - Like `karpathy/llm.c`, `GPT` stores a pre-allocated `Activations` struct (and `Gradients` struct matching `Parameters`).
   - `forward()` computes layer outputs and caches intermediate tensors needed for gradients (`ln_mean`, `ln_rstd`, `qkv`, `att_probs`, `mlp_h`, etc.).
   - `backward()` walks layers in reverse, accumulating parameter gradients and propagating activation gradients.
   - *Why*: Eliminates dynamic graph allocation overhead on GPU, makes memory usage static and predictable, and makes every derivative explicit for documentation.

2. **`GpuTensor` Abstraction (`tensor.mojo`)**:
   - Wraps Mojo's `DeviceContext` device buffer (`float32`), shape `(d0, d1, d2, d3)` / stride metadata, and helper methods to construct `LayoutTensor` views for kernel dispatch, plus `to_host()` / `from_host()` for initialization, testing, and checkpointing.
   - All parameters, activations, and gradients stay resident on the Metal GPU during training steps; host transfers happen only for batch token IDs, scalar loss logging, and checkpoints.

3. **Metal GPU Kernel Design (`kernels/*.mojo`)**:
   - **MatMul (`matmul.mojo`)**: Threadgroup-tiled 2D matrix multiplication using shared/threadgroup memory, supporting `A @ B`, `A @ B^T`, and `A^T @ B` (so batched linear layers and their backward passes share one clean, documented pattern).
   - **LayerNorm & Softmax (`layernorm.mojo`, `attention.mojo`)**: One threadgroup (or warp-level reduction) per row/token, computing mean/variance or max/sum-exp in parallel before normalizing.
   - **Cross-Entropy (`loss.mojo`)**: Fused log-softmax + NLL loss forward and `probs - one_hot` backward scaled by `1 / (B * T)`, avoiding materializing separate huge gradient buffers on host.
   - **Embedding Backward (`embedding.mojo`)**: Accumulates gradients into `wte` / `wpe` safely (avoiding write races when multiple tokens in a batch share the same token ID).

4. **Binary Formats (`data.mojo`, `checkpoint.mojo`)**:
   - **Dataset**: `train.bin` / `val.bin` store contiguous `uint16` (or `uint32` for >65k vocab) token IDs, matching nanoGPT's `prepare.py` convention, plus a small metadata file for `vocab_size` and char-level vocab mapping when using `shakespeare_char`.
   - **Weights / Checkpoints**: Simple binary format with a magic header (`NGPT`), version, `GPTConfig` fields, step/loss metadata, and raw `float32` parameter tensors in deterministic struct order. `scripts/export_gpt2.py` exports HuggingFace `gpt2` (`124M`, etc.) into this exact format.

### 5.3 Verification Strategy
- **Toolchain smoke test**: Verify `DeviceContext` detects Apple Silicon Metal GPU and passes a simple vector-add kernel.
- **Kernel unit tests (`tests/test_kernels.mojo`)**: Every GPU kernel is tested against a straightforward CPU reference implementation in Mojo (`atol=1e-4` / `rtol=1e-4` for `float32`).
- **Model & gradient tests (`tests/test_model.mojo`)**:
  - Finite-difference gradient check on a tiny GPT config (`n_layer=2, n_head=2, n_embd=16`).
  - Single-batch overfit test: verify training loss drops near zero within ~50 steps.
- **End-to-end run**: Train `shakespeare_char` on Metal GPU, save checkpoint, and generate coherent Shakespeare-style text with `sample.mojo`.

## 6. Left to the Builder
- Exact Mojo module import paths for the installed `mojo` / `max` version (verified once `pixi` + `mojo` are installed).
- Threadgroup tile sizes (`16x16` vs `32x8`) and launch grid tuning for Apple Silicon Metal.
- Internal helper struct/function naming within modules and CLI flag parsing details for `train.mojo` / `sample.mojo`.
