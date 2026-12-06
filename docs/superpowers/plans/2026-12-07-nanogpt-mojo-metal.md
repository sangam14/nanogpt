# nanoGPT in Pure Mojo with Apple Silicon Metal GPU Kernels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewrite `karpathy/nanoGPT` from scratch in pure Mojo using Apple Silicon Metal GPU kernels, with full CPU-parity tests and explanatory documentation.

**Architecture:** Explicit forward and backward passes (inspired by `llm.c`) over a `GpuTensor` wrapper managing Metal `DeviceContext` buffers and `LayoutTensor` views. All model, training, and sampling execution runs in pure Mojo with zero runtime Python dependencies; Python is used strictly offline for dataset preparation (`prepare.py`), GPT-2 BPE prompt encoding/decoding (`scripts/tokenize.py`), and HuggingFace GPT-2 weight export (`scripts/export_gpt2.py`).

**Tech Stack:** Mojo (via `pixi` + `https://conda.modular.com/max/`), Apple Silicon Metal GPU (`DeviceContext`, `enqueue_function`, `LayoutTensor`), Xcode Metal SDK, Python 3 + `numpy` / `tiktoken` / `transformers` (offline scripts only).

**Spec:** `docs/superpowers/specs/2026-12-07-nanogpt-mojo-metal-design.md`

## Global Constraints
- Target hardware/OS: Apple Silicon (`arm64`) running macOS 15+ (current: macOS 27.2.1) with `/Applications/Xcode.app` Metal compiler active.
- `DType.float32` everywhere in v1 (no FP16/BF16 mixed precision).
- Pure Mojo for all model, training, sampling, and GPU kernel code; no PyTorch or `max.graph` / `max.nn` wrappers.
- Zero runtime Python dependencies during `train.mojo`, `sample.mojo`, or `bench.mojo`.
- Every GPU kernel must have a CPU reference parity test (`atol=1e-4`, `rtol=1e-4`).
- Single-GPU only (no DDP). Training targets small/medium configs (`shakespeare_char`, etc.) with static `Activations`; exported `124M`+ weights target inference & benchmarking.
- All `.mojo` files must include clear docstrings and inline comments explaining tensor shapes, math, and GPU thread mapping.

## Review Focus
1. `xcode-select` pointing to CommandLineTools instead of `/Applications/Xcode.app/Contents/Developer` — Task 1 smoke test checks `has_accelerator()` and `xcrun -sdk macosx metal --version` with an actionable error.
2. Non-tile-multiple tensor dimensions (e.g. `vocab_size=65`, `T=17`) in tiled Metal MatMul — Task 4 tests non-multiple rectangular shapes (`17x35 @ 35x19`).
3. Write-race / lost gradients when multiple batch positions share the same token ID in `embedding_bwd` — Task 6 tests repeated identical token IDs against CPU reference.
4. Input sequence length `T > block_size` during `forward` or `sample` — Task 7 tests explicit bounds error when `T > block_size`.
5. Loading a corrupt or wrong-magic checkpoint file — Task 8 tests invalid magic header rejection.

---

### Task 1: Mojo + Metal Toolchain Setup & Smoke Test

**Files:**
- Create: `pixi.toml`
- Create: `tests/test_metal_smoke.mojo`
- Modify: `README.md`

**Interfaces:**
- Produces: Working `pixi run mojo` environment with Metal GPU execution verified via `tests/test_metal_smoke.mojo`.

- [ ] **Step 1: Install `pixi` (if missing) and configure Xcode developer directory**

Run:
```bash
command -v pixi || curl -fsSL https://pixi.sh/install.sh | sh
```
Ensure `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` (or `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`) and verify:
```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun -sdk macosx metal --version
```
Expected: Prints Apple Metal compiler version without `unable to find utility "metal"`.

- [ ] **Step 2: Create `pixi.toml` and install `mojo`**

Create `pixi.toml` with channels `["https://conda.modular.com/max/", "conda-forge"]`, platform `osx-arm64`, and dependency `mojo = "*"`.
Run:
```bash
pixi install && pixi run mojo --version
```
Expected: Prints installed Mojo version.

- [ ] **Step 3: Write the Metal smoke test in `tests/test_metal_smoke.mojo`**

Write a test that checks `has_accelerator()`, initializes `DeviceContext()`, allocates two `float32` buffers of length `256`, launches a `vector_add` kernel via `enqueue_function`, synchronizes, and asserts `out[i] == a[i] + b[i]` for all `i`.

- [ ] **Step 4: Run the smoke test to verify Metal execution**

Run:
```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_metal_smoke.mojo
```
Expected: Exits 0 and prints pass confirmation.

- [ ] **Step 5: Document setup in `README.md` and commit**

Update `README.md` with the exact `pixi` + `DEVELOPER_DIR` setup and smoke-test command.
```bash
git add pixi.toml tests/test_metal_smoke.mojo README.md
git commit -m "chore: set up pixi, mojo, and Metal GPU smoke test"
```

---

### Task 2: Config & `GpuTensor` Abstraction

**Files:**
- Create: `src/nanogpt/__init__.mojo`
- Create: `src/nanogpt/config.mojo`
- Create: `src/nanogpt/tensor.mojo`
- Test: `tests/test_tensor.mojo`

**Interfaces:**
- Produces:
  - `GPTConfig`: `block_size: Int`, `vocab_size: Int`, `n_layer: Int`, `n_head: Int`, `n_embd: Int`, `dropout: Float32`, `bias: Bool`
  - `TrainConfig`: `batch_size: Int`, `max_iters: Int`, `learning_rate: Float32`, `min_lr: Float32`, `warmup_iters: Int`, `lr_decay_iters: Int`, `weight_decay: Float32`, `beta1: Float32`, `beta2: Float32`, `grad_clip: Float32`, `grad_accum_steps: Int`, `eval_interval: Int`, `eval_iters: Int`, `seed: UInt64`
  - `GpuTensor`: `zeros(ctx, shape)`, `from_host(ctx, data, shape)`, `to_host(ctx) -> List[Float32]`, `numel() -> Int`, `shape` (4D tuple/list with `ndim`), `device_buffer`

- [ ] **Step 1: Write failing tests in `tests/test_tensor.mojo`**

Test `test_tensor_roundtrip` (`from_host` -> `to_host` preserves values and `numel()`), `test_tensor_zeros` (all elements `0.0`), and `test_tensor_invalid_shape` (raises on `<= 0` dimension).

- [ ] **Step 2: Run tests to verify failure**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_tensor.mojo`
Expected: FAIL (modules do not exist).

- [ ] **Step 3: Implement `src/nanogpt/config.mojo`, `src/nanogpt/tensor.mojo`, and `src/nanogpt/__init__.mojo`**

Implement `GPTConfig` (with `shakespeare_char_default()` and `gpt2_124m()` factory methods), `TrainConfig`, and `GpuTensor` wrapping `DeviceContext` device buffers (`DType.float32`) with documented shape/stride invariants and validation on non-positive dimensions.

- [ ] **Step 4: Run tests to verify pass**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_tensor.mojo`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/nanogpt/__init__.mojo src/nanogpt/config.mojo src/nanogpt/tensor.mojo tests/test_tensor.mojo
git commit -m "feat: add GPTConfig, TrainConfig, and GpuTensor wrapper"
```

---

### Task 3: Offline Data Prep & Binary Dataset Loader

**Files:**
- Create: `data/shakespeare_char/prepare.py`
- Create: `data/gpt2/prepare.py`
- Create: `scripts/tokenize.py`
- Create: `src/nanogpt/data.mojo`
- Test: `tests/test_data.mojo`

**Interfaces:**
- Produces:
  - `Dataset`: `load(path: String) raises -> Dataset`, `num_tokens() -> Int`, `get_batch(batch_size: Int, block_size: Int, rng_state: UInt64) -> Tuple[List[Int32], List[Int32]]`
  - `CharTokenizer`: `load(meta_path: String) raises -> CharTokenizer`, `encode(text: String) -> List[Int32]`, `decode(ids: List[Int32]) -> String`, `vocab_size() -> Int`

- [ ] **Step 1: Write failing tests in `tests/test_data.mojo`**

Write tests:
- `test_dataset_get_batch`: Create a temporary binary file of `uint16` tokens `[0, 1, 2, ..., 99]`, load via `Dataset.load`, call `get_batch(2, 8, seed=42)`, assert `len(x) == 16`, `len(y) == 16`, and `y[i] == x[i] + 1` for every position.
- `test_dataset_too_short`: Assert `get_batch` raises if `num_tokens <= block_size`.
- `test_char_tokenizer_roundtrip`: Load a small `meta.json` (`itos`/`stoi`), encode `"hello"`, assert `decode(encode("hello")) == "hello"`.

- [ ] **Step 2: Run tests to verify failure**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_data.mojo`
Expected: FAIL (`data.mojo` not found).

- [ ] **Step 3: Implement `data/shakespeare_char/prepare.py`, `data/gpt2/prepare.py`, `scripts/tokenize.py`, and `src/nanogpt/data.mojo`**

- `data/shakespeare_char/prepare.py`: Downloads TinyShakespeare (if absent), builds char-level `train.bin` (`uint16`), `val.bin` (`uint16`), and `meta.json` (`vocab_size`, `itos`, `stoi`).
- `data/gpt2/prepare.py` & `scripts/tokenize.py`: Offline `tiktoken` (`gpt2`) BPE dataset prep and CLI encode/decode helper (`--encode "prompt"` -> space-separated IDs; `--decode "15496 995"` -> text).
- `src/nanogpt/data.mojo`: Reads `uint16` binary files into `List[Int32]`, implements deterministic PRNG batch sampling, and `CharTokenizer` JSON parsing.

- [ ] **Step 4: Run tests and `shakespeare_char/prepare.py` to verify pass**

Run:
```bash
python3 data/shakespeare_char/prepare.py
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_data.mojo
```
Expected: `train.bin`, `val.bin`, `meta.json` created; all Mojo data tests PASS.

- [ ] **Step 5: Commit**

```bash
git add data/shakespeare_char/prepare.py data/gpt2/prepare.py scripts/tokenize.py src/nanogpt/data.mojo tests/test_data.mojo
git commit -m "feat: add binary dataset loader, char tokenizer, and prep scripts"
```

---

### Task 4: Metal MatMul Kernels (NN, NT, TN)

**Files:**
- Create: `src/nanogpt/kernels/__init__.mojo`
- Create: `src/nanogpt/kernels/matmul.mojo`
- Test: `tests/test_kernels_matmul.mojo`

**Interfaces:**
- Produces:
  - `matmul_nn(ctx, a: GpuTensor, b: GpuTensor, mut c: GpuTensor, M: Int, N: Int, K: Int, batch: Int = 1)` (`C = A @ B`)
  - `matmul_nt(ctx, a: GpuTensor, b: GpuTensor, mut c: GpuTensor, M: Int, N: Int, K: Int, batch: Int = 1)` (`C = A @ B^T`)
  - `matmul_tn(ctx, a: GpuTensor, b: GpuTensor, mut c: GpuTensor, M: Int, N: Int, K: Int, batch: Int = 1, accumulate: Bool = False)` (`C = A^T @ B` or `C += A^T @ B`)

- [ ] **Step 1: Write failing tests in `tests/test_kernels_matmul.mojo`**

Test `matmul_nn`, `matmul_nt`, and `matmul_tn` (`accumulate=False` and `accumulate=True`) against a CPU triple-loop reference on:
1. Tile-aligned `(16, 16) @ (16, 16)`
2. Non-tile-multiple rectangular `(17, 35) @ (35, 19)`
3. Batched `batch=4, M=13, K=21, N=11`
Assert `abs(gpu[i] - cpu[i]) < 1e-4`.

- [ ] **Step 2: Run test to verify failure**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_kernels_matmul.mojo`
Expected: FAIL.

- [ ] **Step 3: Implement threadgroup-tiled Metal matmul kernels in `src/nanogpt/kernels/matmul.mojo`**

Use shared/threadgroup memory tiles (`TILE = 16`), `barrier()` synchronization, bounds checks for non-multiple dimensions, and `block_idx.z` for batched 3D dispatch. Document tile indexing and memory coalescing in comments.

- [ ] **Step 4: Run test to verify pass**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_kernels_matmul.mojo`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/nanogpt/kernels/__init__.mojo src/nanogpt/kernels/matmul.mojo tests/test_kernels_matmul.mojo
git commit -m "feat: add tiled Metal GPU matmul kernels (NN, NT, TN)"
```

---

### Task 5: Elementwise, GELU, & Philox Dropout Kernels

**Files:**
- Create: `src/nanogpt/kernels/elementwise.mojo`
- Test: `tests/test_kernels_elementwise.mojo`

**Interfaces:**
- Produces:
  - `add_into(ctx, a: GpuTensor, b: GpuTensor, mut out: GpuTensor)` (`out = a + b`)
  - `add_inplace(ctx, mut a: GpuTensor, b: GpuTensor)` (`a += b`)
  - `add_bias_fwd(ctx, mut out: GpuTensor, bias: GpuTensor, rows: Int, cols: Int)` & `add_bias_bwd(ctx, dout: GpuTensor, mut dbias: GpuTensor, rows: Int, cols: Int)`
  - `gelu_fwd(ctx, x: GpuTensor, mut out: GpuTensor)` & `gelu_bwd(ctx, x: GpuTensor, dout: GpuTensor, mut dx: GpuTensor)` (exact GPT-2 tanh approximation)
  - `dropout_fwd(ctx, x: GpuTensor, mut out: GpuTensor, mut mask: GpuTensor, p: Float32, seed: UInt64, train: Bool)` & `dropout_bwd(ctx, dout: GpuTensor, mask: GpuTensor, mut dx: GpuTensor, p: Float32)`

- [ ] **Step 1: Write failing tests in `tests/test_kernels_elementwise.mojo`**

Test:
- `add_into`, `add_inplace`, `add_bias_fwd`/`add_bias_bwd` against CPU reference (`atol=1e-4`).
- `gelu_fwd` and `gelu_bwd` against CPU reference and finite-difference check (`atol=1e-4`).
- `dropout_fwd`/`dropout_bwd`: `train=False` or `p=0.0` is identity; `p=0.5` scales kept entries by `2.0`, zeros dropped entries, and `dropout_bwd` applies the exact same mask.

- [ ] **Step 2: Run test to verify failure**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_kernels_elementwise.mojo`
Expected: FAIL.

- [ ] **Step 3: Implement `src/nanogpt/kernels/elementwise.mojo`**

Implement Metal kernels including counter-based Philox-2x32/4x32 PRNG keyed by `(seed, global_idx)` so dropout is stateless and reproducible.

- [ ] **Step 4: Run test to verify pass**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_kernels_elementwise.mojo`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/nanogpt/kernels/elementwise.mojo tests/test_kernels_elementwise.mojo
git commit -m "feat: add elementwise, GELU, and Philox dropout Metal kernels"
```

---

### Task 6: LayerNorm, Causal Softmax Attention, Embedding, & Cross-Entropy Kernels

**Files:**
- Create: `src/nanogpt/kernels/layernorm.mojo`
- Create: `src/nanogpt/kernels/attention.mojo`
- Create: `src/nanogpt/kernels/embedding.mojo`
- Create: `src/nanogpt/kernels/loss.mojo`
- Test: `tests/test_kernels_nn.mojo`

**Interfaces:**
- Produces:
  - `layernorm_fwd(ctx, x, weight, bias, mut out, mut mean, mut rstd, rows, cols, eps=1e-5)`
  - `layernorm_bwd(ctx, dout, x, weight, mean, rstd, mut dx, mut dweight, mut dbias, rows, cols)`
  - `causal_softmax_fwd(ctx, scores, mut probs, B, n_head, T, scale)`
  - `causal_softmax_bwd(ctx, dprobs, probs, mut dscores, B, n_head, T, scale)`
  - `embedding_fwd(ctx, idx_gpu, wte, wpe, mut out, B, T, C)`
  - `embedding_bwd(ctx, idx_gpu, dout, mut dwte, mut dwpe, B, T, C)`
  - `cross_entropy_fwd_bwd(ctx, logits, targets_gpu, mut probs, mut dlogits, B, T, V) -> Float32` (returns mean scalar loss)

- [ ] **Step 1: Write failing tests in `tests/test_kernels_nn.mojo`**

Test each forward/backward pair against CPU reference (`atol=1e-4`), including:
- `layernorm_fwd`/`bwd` on `(B*T=12, C=37)` (non-power-of-two `C`).
- `causal_softmax_fwd`/`bwd` verifying upper triangle (`col > row`) is strictly `0.0` in `probs` and `dscores`.
- `embedding_fwd`/`bwd` with **repeated identical token IDs** (e.g., `[5, 5, 5, 5]`) to verify race-free gradient accumulation into `dwte[5]`.
- `cross_entropy_fwd_bwd` verifying scalar loss and `dlogits` sum-to-zero per row.

- [ ] **Step 2: Run test to verify failure**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_kernels_nn.mojo`
Expected: FAIL.

- [ ] **Step 3: Implement `layernorm.mojo`, `attention.mojo`, `embedding.mojo`, and `loss.mojo`**

Use threadgroup parallel reductions for LayerNorm and Softmax; for `embedding_bwd`, avoid write races across `(b, t)` pairs (e.g., atomic float add or one thread per `(vocab_id, c)` / segmented pass). Document every gradient equation in docstrings.

- [ ] **Step 4: Run test to verify pass**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_kernels_nn.mojo`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/nanogpt/kernels/layernorm.mojo src/nanogpt/kernels/attention.mojo src/nanogpt/kernels/embedding.mojo src/nanogpt/kernels/loss.mojo tests/test_kernels_nn.mojo
git commit -m "feat: add LayerNorm, causal softmax, embedding, and cross-entropy kernels"
```

---

### Task 7: `GPT` Model (`forward` & `backward`)

**Files:**
- Create: `src/nanogpt/model.mojo`
- Test: `tests/test_model.mojo`

**Interfaces:**
- Consumes: `GPTConfig`, `GpuTensor`, and all `kernels/*.mojo` from Tasks 2, 4, 5, 6.
- Produces:
  - `GPT`: `init(ctx, config: GPTConfig, batch_size: Int, seq_len: Int)`, `init_weights(seed: UInt64)`, `forward(idx: List[Int32], targets: Optional[List[Int32]], train_mode: Bool, seed: UInt64) raises -> Float32`, `backward() raises`, `zero_grad()`, `param_tensors() -> List[Ptr]`, `grad_tensors() -> List[Ptr]`, `num_parameters() -> Int`

- [ ] **Step 1: Write failing tests in `tests/test_model.mojo`**

Test:
- `test_gpt_bounds_check`: Calling `forward` with `seq_len > config.block_size` raises an explicit error.
- `test_gpt_finite_diff`: Tiny `GPTConfig(block_size=8, vocab_size=11, n_layer=2, n_head=2, n_embd=16, dropout=0.0, bias=True)`. Run `forward` + `backward`, then perturb sampled weights in `wte`, `wpe`, `c_attn`, `c_proj`, `mlp.c_fc`, `ln_f` by `eps=1e-3` and verify `(L(w+eps) - L(w-eps)) / (2*eps)` matches analytical gradient (`atol=1e-2` for float32 finite diff).
- `test_gpt_weight_tying`: Verify `lm_head` uses `wte` and `dwte` receives both LM-head and embedding gradients.

- [ ] **Step 2: Run test to verify failure**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_model.mojo`
Expected: FAIL.

- [ ] **Step 3: Implement `src/nanogpt/model.mojo`**

Implement `GPTParameters`, `GPTGradients`, `GPTActivations`, and `GPT` with GPT-2 weight initialization (`std=0.02`, residual projections scaled by `0.02 / sqrt(2 * n_layer)`), QKV head splitting/merging kernels or layout views, weight tying, and explicit `forward()` / `backward()`.

- [ ] **Step 4: Run test to verify pass**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_model.mojo`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/nanogpt/model.mojo tests/test_model.mojo
git commit -m "feat: implement GPT model with explicit forward and backward passes"
```

---

### Task 8: Optimizer, Checkpointing, & HuggingFace GPT-2 Export

**Files:**
- Create: `src/nanogpt/kernels/optimizer.mojo`
- Create: `src/nanogpt/checkpoint.mojo`
- Create: `scripts/export_gpt2.py`
- Test: `tests/test_optimizer_ckpt.mojo`

**Interfaces:**
- Produces:
  - `grad_norm_sq(ctx, tensor: GpuTensor) -> Float32`, `scale_tensor(ctx, mut tensor: GpuTensor, scale: Float32)`
  - `adamw_step(ctx, mut param: GpuTensor, grad: GpuTensor, mut m: GpuTensor, mut v: GpuTensor, lr: Float32, beta1: Float32, beta2: Float32, eps: Float32, weight_decay: Float32, step: Int)`
  - `save_checkpoint(path: String, model: GPT, step: Int, val_loss: Float32) raises`
  - `load_checkpoint(ctx, path: String, batch_size: Int, seq_len: Int) raises -> Tuple[GPT, Int, Float32]`

- [ ] **Step 1: Write failing tests in `tests/test_optimizer_ckpt.mojo`**

Test:
- `test_adamw_parity`: 3 steps of `adamw_step` vs CPU reference (`atol=1e-5`).
- `test_grad_clip`: `grad_norm_sq` + `scale_tensor` clips global norm to `1.0`.
- `test_checkpoint_roundtrip`: Save tiny `GPT`, reload, run `forward` on same batch, assert identical loss (`atol=1e-6`).
- `test_checkpoint_invalid_magic`: Write garbage bytes to a temp file, assert `load_checkpoint` raises with invalid magic header error.

- [ ] **Step 2: Run test to verify failure**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_optimizer_ckpt.mojo`
Expected: FAIL.

- [ ] **Step 3: Implement `optimizer.mojo`, `checkpoint.mojo`, and `scripts/export_gpt2.py`**

Define `NGPT` binary checkpoint format (magic `"NGPT"`, version `1`, `GPTConfig` fields, `step`, `val_loss`, contiguous `float32` weights in deterministic `GPTParameters` order). `scripts/export_gpt2.py` loads HF `gpt2` (`124M`, etc.), transposes Conv1D weights to `(out_features, in_features)` / linear layout expected by `model.mojo`, and writes the `NGPT` file.

- [ ] **Step 4: Run test to verify pass**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_optimizer_ckpt.mojo`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/nanogpt/kernels/optimizer.mojo src/nanogpt/checkpoint.mojo scripts/export_gpt2.py tests/test_optimizer_ckpt.mojo
git commit -m "feat: add AdamW Metal kernel, binary checkpointing, and GPT-2 exporter"
```

---

### Task 9: `train.mojo`, `sample.mojo`, `bench.mojo` CLIs & End-to-End Verification

**Files:**
- Create: `src/nanogpt/train.mojo`
- Create: `src/nanogpt/sample.mojo`
- Create: `src/nanogpt/bench.mojo`
- Test: `tests/test_e2e.mojo`

**Interfaces:**
- Consumes: `GPT`, `Dataset`, `CharTokenizer`, `adamw_step`, `save_checkpoint`, `load_checkpoint`.
- Produces: Runnable CLI entrypoints `train.mojo`, `sample.mojo`, `bench.mojo`.

- [ ] **Step 1: Write failing end-to-end tests in `tests/test_e2e.mojo`**

Test:
- `test_overfit_single_batch`: Tiny `GPT`, run 50 steps of `forward` + `backward` + `adamw_step` on a single fixed batch; assert final loss `< 0.1` (and `< initial_loss * 0.1`).
- `test_sample_deterministic`: Generate 16 tokens twice with `seed=123`, `temperature=0.8`, `top_k=5`; assert identical token sequences.

- [ ] **Step 2: Run test to verify failure**

Run: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_e2e.mojo`
Expected: FAIL.

- [ ] **Step 3: Implement `train.mojo`, `sample.mojo`, and `bench.mojo`**

- `train.mojo`: Cosine LR decay with linear warmup, gradient accumulation, gradient clipping, periodic `val.bin` evaluation, best-checkpoint saving.
- `sample.mojo`: Loads `NGPT` checkpoint, supports `--meta` (`CharTokenizer` for `shakespeare_char`) or `--tokens` / raw token IDs (paired with `scripts/tokenize.py`), temperature scaling, top-k filtering, and categorical sampling.
- `bench.mojo`: Warms up GPU and reports ms/iter and tokens/sec.

- [ ] **Step 4: Run `test_e2e.mojo` and a short `shakespeare_char` training + sampling smoke run**

Run:
```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo tests/test_e2e.mojo
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/nanogpt/train.mojo src/nanogpt/sample.mojo src/nanogpt/bench.mojo tests/test_e2e.mojo
git commit -m "feat: add train, sample, and bench Mojo CLIs with e2e tests"
```

---

### Task 10: Explanatory Documentation Suite

**Files:**
- Create: `docs/01-architecture.md`
- Create: `docs/02-metal-gpu-mojo.md`
- Create: `docs/03-forward-backward.md`
- Create: `docs/04-training-sampling.md`
- Modify: `README.md`

**Interfaces:**
- Produces: Complete, code-linked educational documentation explaining every module, kernel, and formula in the repository.

- [ ] **Step 1: Write `docs/01-architecture.md` through `docs/04-training-sampling.md`**

Each guide references the exact file paths, struct names, and kernel signatures implemented in Tasks 2–9, including tensor shape tables, Metal threadgroup diagrams (Mermaid), and explicit backward-pass derivations.

- [ ] **Step 2: Update `README.md` with full quickstart, architecture map, and links to `docs/`**

Include exact commands to prepare `shakespeare_char`, run tests, train on Metal GPU, sample text, and export/sample HF GPT-2 `124M`.

- [ ] **Step 3: Verify all commands and file links in `README.md` and `docs/`**

Run the full test suite one final time:
```bash
for t in tests/test_*.mojo; do DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer pixi run mojo "$t"; done
```
Expected: All test files exit 0.

- [ ] **Step 4: Commit**

```bash
git add docs/01-architecture.md docs/02-metal-gpu-mojo.md docs/03-forward-backward.md docs/04-training-sampling.md README.md
git commit -m "docs: add explanatory walkthroughs and complete README"
```
