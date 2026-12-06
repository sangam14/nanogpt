# nanoGPT in Pure Mojo (Apple Silicon Metal)

A from-scratch implementation of [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), Vision Transformers, Attention Variants, and modern Sequence/Vision Architectures in **pure Mojo** with custom **Apple Silicon Metal GPU kernels**, unified behind one CLI dispatcher (`src/nanogpt/cli.mojo`).

## Explanatory Guides

- [01 — Architecture & Data Flow](docs/01-architecture.md)
- [02 — Metal GPU Programming in Mojo](docs/02-metal-gpu-mojo.md)
- [03 — Forward & Backward Math Reference](docs/03-forward-backward.md)
- [04 — Training, Checkpointing, Evaluation & Sampling](docs/04-training-sampling.md)
- [05 — Vision Transformer (ViT)](docs/05-vision-transformer.md)
- [06 — Modern LLM Features (Packing, BPE, RoPE, KV Cache, Speculative, MTP)](docs/06-modern-llm-features.md)
- [07 — Architectures & Attention Variants + Metal Benchmarks](docs/07-architectures-and-attention.md)

## Prerequisites (macOS Apple Silicon)

1. **macOS 15+** with **Xcode** installed and the Metal Toolchain enabled:
   ```bash
   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
   sudo xcodebuild -license accept
   sudo xcodebuild -runFirstLaunch
   xcodebuild -downloadComponent MetalToolchain
   ```
   *(Or prefix `pixi run` with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`.)*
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

### 2. Prepare Real Datasets (Generated Files Are Gitignored)

No generated `.bin` datasets, checkpoints, or mock inputs are stored in the repository. Generate the datasets locally before running `train`, `eval`, or `bench`:

```bash
# Character-level TinyShakespeare (train.bin, val.bin, meta.json)
python3 data/shakespeare_char/prepare.py

# CIFAR-10 RGB binaries (train_images.bin, train_labels.bin, test_*.bin)
python3 data/cifar10/prepare.py
```

### 3. Unified CLI (`src/nanogpt/cli.mojo`)

All commands route through `src/nanogpt/cli.mojo <train|eval|sample|bench>` (run `--help` on any subcommand for full options):

```bash
pixi run mojo -I src src/nanogpt/cli.mojo --help
```

#### Train Any LM or Vision Architecture (`train`)

Supported `--arch` values:
- **Language Models** (`data/shakespeare_char`): `gpt` (default), `moe`, `mamba`, `rnn`, `lstm`, `mtp`
- **Vision Models** (`data/cifar10`): `vit`, `mixer`, `resnet`, `dit`

```bash
# Train GPT with RoPE & sequence packing + doc-masked causal attention
pixi run mojo -I src src/nanogpt/cli.mojo train \
  --arch gpt --data-dir data/shakespeare_char \
  --max-iters 500 --batch-size 8 --block-size 128 \
  --use-rope true --packed true --out ckpt_shakespeare.ckpt

# Train Mixture-of-Experts or Mamba SSM
pixi run mojo -I src src/nanogpt/cli.mojo train --arch moe --n-experts 4 --top-k 2 --max-iters 200
pixi run mojo -I src src/nanogpt/cli.mojo train --arch mamba --d-state 16 --d-conv 4 --max-iters 200

# Train Multi-Token Prediction + RoPE
pixi run mojo -I src src/nanogpt/cli.mojo train --arch mtp --mtp-n 4 --max-iters 200 --block-size 64

# Train CIFAR-10 Vision models (vit, mixer, resnet, dit)
pixi run mojo -I src src/nanogpt/cli.mojo train --arch vit --max-iters 500 --batch-size 32 --predict 8
pixi run mojo -I src src/nanogpt/cli.mojo train --arch dit --max-iters 200 --batch-size 16
```

#### Evaluate Checkpoints (`eval`)

```bash
pixi run mojo -I src src/nanogpt/cli.mojo eval \
  --ckpt ckpt_shakespeare.ckpt \
  --data-dir data/shakespeare_char \
  --split val --eval-iters 20
```

#### Sample Text (`sample`)

```bash
# Fast O(T) KV-cached generation (default: --kv-cache true)
pixi run mojo -I src src/nanogpt/cli.mojo sample \
  --ckpt ckpt_shakespeare.ckpt \
  --meta data/shakespeare_char/meta.json \
  --prompt "ROMEO:" --max-new-tokens 200

# Speculative decoding with a smaller draft checkpoint
pixi run mojo -I src src/nanogpt/cli.mojo sample \
  --ckpt gpt2_124m.ckpt --draft-ckpt ckpt_draft.ckpt --gamma 4 --tokens "15496"
```

#### Benchmark Metal GPU Throughput (`bench`)

```bash
# Benchmark a single architecture (loads real datasets; zero mock data)
pixi run mojo -I src src/nanogpt/cli.mojo bench --arch mamba --batch-size 8 --block-size 64 --iters 100

# Benchmark all 9 architectures (GPT, RNN, LSTM, MoE, Mamba, ViT, MLP-Mixer, ResNet, DiT)
pixi run mojo -I src src/nanogpt/cli.mojo bench --arch all --iters 100
```

#### Export & Run HuggingFace GPT-2 (`124M`)

```bash
python3 scripts/export_gpt2.py --model gpt2 --out gpt2_124m.ckpt
IDS=$(python3 scripts/tokenize.py --encode "In a shocking finding, scientist discovered")
OUT=$(pixi run mojo -I src src/nanogpt/cli.mojo sample --ckpt gpt2_124m.ckpt --tokens "$IDS" --max-new-tokens 40)
python3 scripts/tokenize.py --decode "$OUT"
```

*(Direct module entrypoints `train.mojo`, `train_vit.mojo`, `train_mtp.mojo`, `sample.mojo`, `bench.mojo`, and `bench_architectures.mojo` also remain runnable standalone.)*
