# nanoGPT in Pure Mojo (Apple Silicon Metal)

A from-scratch rewrite of [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) in **Mojo** with custom **Apple Silicon Metal GPU kernels**, built and documented to explain every layer, kernel, and gradient step.

## Explanatory Guides

- [01 — Architecture & Data Flow](docs/01-architecture.md)
- [02 — Metal GPU Programming in Mojo](docs/02-metal-gpu-mojo.md)
- [03 — Forward & Backward Math Reference](docs/03-forward-backward.md)
- [04 — Training, Checkpointing, & Sampling](docs/04-training-sampling.md)
- [05 — Vision Transformer (ViT)](docs/05-vision-transformer.md)
- [06 — Modern LLM Features (Packing, BPE, RoPE, KV Cache, Speculative, MTP)](docs/06-modern-llm-features.md)
- [07 — Architectures & Attention Variants (GQA, Cross, Sparse, Linear, MLA, Mixer, RNN, LSTM, ResNet, DiT, MoE, Mamba)](docs/07-architectures-and-attention.md)

## Prerequisites (macOS Apple Silicon)

1. **macOS 15+** with **Xcode** installed and the Metal Toolchain enabled:
   ```bash
   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
   sudo xcodebuild -license accept
   sudo xcodebuild -runFirstLaunch
   xcodebuild -downloadComponent MetalToolchain
   ```
   *(If you don't want to change the system-wide `xcode-select`, you can instead prefix `pixi run` commands with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`.)*
2. **Pixi** package manager:
   ```bash
   curl -fsSL https://pixi.sh/install.sh | sh
   ```

## Quickstart

### 1. Install Mojo & Run the Test Suite

```bash
pixi install
for t in tests/test_*.mojo; do
  pixi run mojo -I src "$t"
done
```

### 2. Train & Sample on TinyShakespeare (Character-Level)

```bash
# Prepare train.bin, val.bin, and meta.json
python3 data/shakespeare_char/prepare.py

# Train on Metal GPU (or resume with --resume ckpt_shakespeare.ckpt)
pixi run mojo -I src src/nanogpt/train.mojo \
  --data-dir data/shakespeare_char \
  --max-iters 500 \
  --batch-size 8 \
  --block-size 128 \
  --out ckpt_shakespeare.ckpt

# Sample text from the checkpoint
pixi run mojo -I src src/nanogpt/sample.mojo \
  --ckpt ckpt_shakespeare.ckpt \
  --meta data/shakespeare_char/meta.json \
  --prompt "ROMEO:" \
  --max-new-tokens 200
```

### 3. Inference with Exported HuggingFace GPT-2 (`124M`)

```bash
# Export GPT-2 weights to NGPT binary format (one-time offline step)
python3 scripts/export_gpt2.py --model gpt2 --out gpt2_124m.ckpt

# Encode prompt -> sample token IDs in pure Mojo -> decode output
IDS=$(python3 scripts/tokenize.py --encode "In a shocking finding, scientist discovered")
OUT=$(pixi run mojo -I src src/nanogpt/sample.mojo --ckpt gpt2_124m.ckpt --tokens "$IDS" --max-new-tokens 40)
python3 scripts/tokenize.py --decode "$OUT"
```

### 4. Benchmark Metal GPU Throughput

```bash
pixi run mojo -I src src/nanogpt/bench.mojo --batch-size 8 --block-size 128 --iters 10
# Or benchmark a saved checkpoint:
pixi run mojo -I src src/nanogpt/bench.mojo --ckpt ckpt_shakespeare.ckpt --batch-size 4 --block-size 128 --iters 10
```

### 5. Train Vision Transformer (ViT) on CIFAR-10

```bash
# Prepare HuggingFace uoft-cs/cifar10 binary files
python3 data/cifar10/prepare.py

# Train ViT on Metal GPU and evaluate test accuracy
pixi run mojo -I src src/nanogpt/train_vit.mojo --max-iters 500 --batch-size 32 --eval-interval 100
```

### 6. Train Multi-Token Prediction (MTP) + RoPE

```bash
pixi run mojo -I src src/nanogpt/train_mtp.mojo --mtp-n 4 --max-iters 200 --batch-size 8 --block-size 64
```


pixi run mojo -I src src/nanogpt/sample.mojo --ckpt ckpt_shakespeare.ckpt --meta data/shakespeare_char/meta.json --prompt "JULIET:" --max-new-tokens 300