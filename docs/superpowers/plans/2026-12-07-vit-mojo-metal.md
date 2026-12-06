# Vision Transformer (ViT) in Pure Mojo (Apple Silicon Metal) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a pure-Mojo Vision Transformer (ViT) with Apple Silicon Metal GPU kernels, trained and evaluated on HuggingFace `uoft-cs/cifar10`.

**Architecture:** Reuses `BlockTensors`, `BlockActivations`, and all existing Metal kernels (`matmul`, `layernorm`, `gelu`, `dropout`, `adamw`, `cross_entropy`). Adds bidirectional `softmax_fwd`/`softmax_bwd` in `kernels/attention.mojo`, patch/CLS/pos-embed kernels in `kernels/patch_embed.mojo`, `ViT` in `src/nanogpt/vit.mojo`, and `src/nanogpt/train_vit.mojo`.

**Tech Stack:** Mojo 1.2.0 + MAX 26.7 (`max.gpu`), Apple Silicon Metal, HuggingFace `datasets` (offline `data/cifar10/prepare.py`).

**Spec:** `docs/superpowers/specs/2026-12-07-vit-mojo-metal-design.md`

---

### Task 1: `ViTConfig` & CIFAR-10 Dataset Prep + Loader
- **Files**: `src/nanogpt/config.mojo`, `data/cifar10/prepare.py`, `src/nanogpt/data.mojo`, `tests/test_vit.mojo`
- **Steps**:
  1. Write failing `test_vit_config_and_dataset` in `tests/test_vit.mojo`.
  2. Run `mojo -I src tests/test_vit.mojo` (expect RED).
  3. Add `ViTConfig` (`cifar10_default()`) to `config.mojo`, `ImageDataset` to `data.mojo`, and `data/cifar10/prepare.py` (exports `train_images.bin`, `train_labels.bin`, `test_images.bin`, `test_labels.bin` with uint8 RGB normalized to `[-1, 1]` in `ImageDataset`).
  4. Run `python3 data/cifar10/prepare.py` and `tests/test_vit.mojo` (expect GREEN), commit.

### Task 2: Bidirectional Softmax & Patch/CLS/Pos Embedding Metal Kernels
- **Files**: `src/nanogpt/kernels/attention.mojo`, `src/nanogpt/kernels/patch_embed.mojo`, `tests/test_vit.mojo`
- **Steps**:
  1. Write failing `test_bidirectional_softmax` and `test_patch_embed_and_cls` in `tests/test_vit.mojo`.
  2. Run (expect RED).
  3. Add `softmax_fwd`/`softmax_bwd` (non-causal) to `attention.mojo`, and `patchify_fwd`/`patchify_bwd`, `cls_pos_add_fwd`/`cls_pos_add_bwd`, `cls_pool_fwd`/`cls_pool_bwd` to `patch_embed.mojo`.
  4. Run `tests/test_vit.mojo` (expect GREEN), commit.

### Task 3: `ViT` Model (`forward`, `backward`, `num_parameters`)
- **Files**: `src/nanogpt/vit.mojo`, `tests/test_vit.mojo`
- **Steps**:
  1. Write failing `test_vit_finite_diff` (tiny ViT `img_size=8, patch_size=4, n_layer=2, n_head=2, n_embd=16, num_classes=4`) and `test_vit_overfit_batch` in `tests/test_vit.mojo`.
  2. Run (expect RED).
  3. Implement `ViTParameters`, `ViT`, `ViTAdamWState`, `step_vit_adamw` in `src/nanogpt/vit.mojo`.
  4. Run `tests/test_vit.mojo` (expect GREEN), commit.

### Task 4: `train_vit.mojo` CLI, CIFAR-10 Training Run, & `docs/05-vision-transformer.md`
- **Files**: `src/nanogpt/train_vit.mojo`, `docs/05-vision-transformer.md`, `README.md`
- **Steps**:
  1. Implement `train_vit.mojo` (trains ViT on CIFAR-10, evaluates test loss & top-1 accuracy).
  2. Write `docs/05-vision-transformer.md` and update `README.md`.
  3. Run a real CIFAR-10 training run (`train_vit.mojo`) and full test suite (`tests/test_*.mojo`), commit.
