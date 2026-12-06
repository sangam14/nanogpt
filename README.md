# nanoGPT in Pure Mojo (Apple Silicon Metal GPU)

> **Learn how modern AI models work from first principles** — every tensor, Metal GPU shader, forward pass, hand-derived backward gradient, optimizer step, and architecture is written cleanly in pure Mojo without PyTorch or high-level autograd frameworks.

Whether you want to understand how a Transformer generates text, how register-blocked Metal GPU matrix multiplication works under the hood, or how newer ideas like **RoPE**, **GQA**, **MLA**, **MoE**, **DiT**, and **Mamba** compare in both math and real GPU speed, follow the seven step-by-step learning guides below.

---

## Learning Curriculum (`docs/`)

Read these in order — each lesson builds directly on the previous one, pairing intuition and worked diagrams with exact file links to the runnable Mojo code:

| Lesson | Topic | What You Will Learn |
|---|---|---|
| [**01 — Architecture & Data Flow**](docs/01-architecture.md) | System Design | How explicit forward/backward works without an autograd tape, tensor shape walkthrough (`[B, T] -> [B*T, V]`), and weight tying. |
| [**02 — Metal GPU Programming in Mojo**](docs/02-metal-gpu-mojo.md) | GPU Kernels | Grid/Threadgroup/Thread model on Apple Silicon, `2×2` register-blocked tiled matmul, shared-memory reductions, and race-free gradients. |
| [**03 — Calculus & Backpropagation by Hand**](docs/03-forward-backward.md) | Math Derivations | Step-by-step forward & backward calculus for Linear, LayerNorm, Causal Softmax, GELU, Philox Dropout, and Cross-Entropy. |
| [**04 — Training, Checkpointing & Sampling**](docs/04-training-sampling.md) | Training Loop | Why Transformers need LR warmup + cosine decay, gradient accumulation, AdamW decoupled weight decay, `NGPT` checkpoints, and KV-cached sampling. |
| [**05 — Vision Transformer (`ViT`)**](docs/05-vision-transformer.md) | Vision Models | Turning `32×32×3` CIFAR-10 images into a `65`-token sequence, `[CLS]` pooling, and switching causal masking to bidirectional attention. |
| [**06 — Modern LLM Production Tricks**](docs/06-modern-llm-features.md) | LLM Systems | Document-masked Sequence Packing, pure-Mojo BPE, RoPE rotations, $O(T)$ KV Caching, Speculative Decoding, and Multi-Token Prediction (MTP). |
| [**07 — Attention Variants & Architectures**](docs/07-architectures-and-attention.md) | Model Zoo | Intuition, diagrams, math, and live Metal GPU benchmarks for **GQA, Cross, Sparse, Linear, MLA, MLP-Mixer, RNN, LSTM, ResNet, DiT, MoE, and Mamba**. |

---

## Prerequisites (macOS Apple Silicon)

1. **macOS 15+** with **Xcode** installed and the Metal Toolchain enabled:
   ```bash
   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
   sudo xcodebuild -license accept
   sudo xcodebuild -runFirstLaunch
   xcodebuild -downloadComponent MetalToolchain
   ```
   *(Alternatively, prefix `pixi run` commands with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`.)*
2. **Pixi** package manager:
   ```bash
   curl -fsSL https://pixi.sh/install.sh | sh
   ```

---

## Quickstart & Hands-On Experiments

### 1. Verify Every Kernel, Gradient Check & Model Test

```bash
pixi install
for t in tests/test_*.mojo; do
  pixi run mojo -I src "$t"
done
```

### 2. Prepare Real Datasets Locally

No mock datasets, pre-downloaded binaries, or binary checkpoints are stored in git. Generate them locally on demand:

```bash
# Character-level TinyShakespeare (train.bin, val.bin, meta.json)
python3 data/shakespeare_char/prepare.py

# CIFAR-10 RGB binaries (train_images.bin, train_labels.bin, test_*.bin)
python3 data/cifar10/prepare.py
```

### 3. Unified CLI (`src/nanogpt/cli.mojo`)

Every workflow runs through one entrypoint (`train`, `eval`, `sample`, `bench`). Pass `--help` to any subcommand to explore its flags:

```bash
pixi run mojo -I src src/nanogpt/cli.mojo --help
```

- **Train any Language or Vision architecture (`gpt`, `moe`, `mamba`, `rnn`, `lstm`, `mtp`, `vit`, `mixer`, `resnet`, `dit`)**:
  ```bash
  # Standard GPT with RoPE & sequence packing + document masking
  pixi run mojo -I src src/nanogpt/cli.mojo train \
    --arch gpt --data-dir data/shakespeare_char \
    --max-iters 500 --batch-size 8 --block-size 128 \
    --use-rope true --packed true --out ckpt_shakespeare.ckpt

  # Sparse Top-k Mixture-of-Experts or Mamba Selective SSM
  pixi run mojo -I src src/nanogpt/cli.mojo train --arch moe --n-experts 4 --top-k 2 --max-iters 200
  pixi run mojo -I src src/nanogpt/cli.mojo train --arch mamba --d-state 16 --d-conv 4 --max-iters 200

  # Vision Transformer on CIFAR-10 with test predictions
  pixi run mojo -I src src/nanogpt/cli.mojo train --arch vit --max-iters 500 --batch-size 32 --predict 8
  ```
- **Evaluate checkpoint validation loss & perplexity (`eval`)**:
  ```bash
  pixi run mojo -I src src/nanogpt/cli.mojo eval --ckpt ckpt_shakespeare.ckpt --split val
  ```
- **Generate text with $O(T)$ KV cache or Speculative Decoding (`sample`)**:
  ```bash
  pixi run mojo -I src src/nanogpt/cli.mojo sample \
    --ckpt ckpt_shakespeare.ckpt --meta data/shakespeare_char/meta.json \
    --prompt "ROMEO:" --max-new-tokens 200 --kv-cache true
  ```
- **Compare Metal GPU speed & convergence across architectures (`bench`)**:
  ```bash
  pixi run mojo -I src src/nanogpt/cli.mojo bench --arch all --iters 100
  ```
- **Run exported HuggingFace GPT-2 (`124M`)**:
  ```bash
  python3 scripts/export_gpt2.py --model gpt2 --out gpt2_124m.ckpt
  IDS=$(python3 scripts/tokenize.py --encode "In a shocking finding, scientist discovered")
  OUT=$(pixi run mojo -I src src/nanogpt/cli.mojo sample --ckpt gpt2_124m.ckpt --tokens "$IDS" --max-new-tokens 40)
  python3 scripts/tokenize.py --decode "$OUT"
  ```

*(Standalone module files like `train.mojo`, `train_vit.mojo`, `train_mtp.mojo`, `sample.mojo`, `bench.mojo`, and `bench_architectures.mojo` also remain directly runnable.)*
