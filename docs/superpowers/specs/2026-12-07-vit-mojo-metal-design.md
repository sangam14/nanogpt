# Vision Transformer (ViT) in Pure Mojo (Apple Silicon Metal) — Design

## 1. Intent & Why
Extend the pure-Mojo Apple Silicon Metal Transformer stack to support a **Vision Transformer (ViT)** image classifier, trained and evaluated on HuggingFace's **CIFAR-10** (`uoft-cs/cifar10`, 32×32 RGB, 10 classes), and document how ViT adapts the GPT decoder architecture to vision.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **CIFAR-10 offline data prep (`data/cifar10/prepare.py`)**:
  - Uses HuggingFace `datasets` (`load_dataset("uoft-cs/cifar10")`) to export normalized `float32` image patches (or `uint8` RGB images normalized in Mojo) + `int32` labels into simple binary files (`train_images.bin`, `train_labels.bin`, `test_images.bin`, `test_labels.bin`).
- **Bidirectional (non-causal) Attention**:
  - Add `softmax_fwd` and `softmax_bwd` (without causal masking) in `src/nanogpt/kernels/attention.mojo` so every patch token attends to all `N + 1` tokens (`[CLS]` + `N` patches).
- **Patch Embedding, `[CLS]` Token, & Positional Embedding**:
  - Split `[B, H, W, 3]` (e.g. `32×32×3`) into `N = (H/P)*(W/P)` flattened patches of dimension `P*P*3` (for `P=4`, `N=64`, `patch_dim=48`), project via linear layer `patch_proj[C, patch_dim]` (`matmul_nt` + bias), prepend learnable `cls_token[1, C]`, and add learnable `pos_embed[N+1, C]`.
  - Provide explicit GPU backward kernels (`patch_cls_pos_fwd` / `patch_cls_pos_bwd` or clean composition of `patchify_fwd`/`bwd` + `cls_pos_add_fwd`/`bwd`).
- **`ViT` Model (`src/nanogpt/vit.mojo`)**:
  - Reuses `BlockTensors`, `BlockActivations`, `matmul_{nn,nt,tn}`, `layernorm_{fwd,bwd}`, `gelu_{fwd,bwd}`, `dropout_{fwd,bwd}`, `add_into`, `add_inplace`, `add_bias_{fwd,bwd}`, and `cross_entropy_fwd_bwd_inplace` from the existing GPT stack.
  - Extracts `[CLS]` token (`index 0` of each sequence in `ln_f_out`), projects `[B, C] -> [B, num_classes]` via `head_w[num_classes, C]` + `head_b[num_classes]`, and computes cross-entropy loss + top-1 accuracy.
- **Training & Evaluation CLI (`src/nanogpt/train_vit.mojo`)**:
  - Trains ViT on CIFAR-10 with AdamW + cosine LR schedule, logs train loss & test accuracy, and saves best checkpoint.
- **Verification & Documentation**:
  - `tests/test_vit.mojo`: CPU parity for `softmax_fwd`/`bwd` (bidirectional), patch/CLS/pos forward & backward, and finite-difference gradient check on a tiny ViT (`n_layer=2, n_head=2, n_embd=16`) + single-batch overfit test.
  - `docs/05-vision-transformer.md` + `README.md` ViT quickstart.

### Non-Goals
- Pretrained ImageNet ViT weight loading or 224×224 data augmentation pipelines (random crop/flip) in v1 — keep v1 focused on clean ViT architecture, Metal kernels, and verifying real CIFAR-10 training + accuracy.
- Wrapping PyTorch or `max.graph`.

### Anti-Goals
- Duplicating Transformer block / LayerNorm / MLP / AdamW code that already exists in `kernels/` and `model.mojo`.

## 3. Architecture & Layout
```text
data/cifar10/prepare.py       # HF uoft-cs/cifar10 -> train/test binary files
src/nanogpt/
├── config.mojo               # Add ViTConfig (img_size, patch_size, in_chans, num_classes, ...)
├── kernels/
│   ├── attention.mojo        # Add bidirectional softmax_fwd / softmax_bwd
│   └── patch_embed.mojo      # Patch extraction/cls/pos_embed fwd & bwd Metal kernels
├── vit.mojo                  # ViT model (reuses BlockTensors, BlockActivations, kernels)
└── train_vit.mojo            # CIFAR-10 training & accuracy evaluation CLI
tests/
└── test_vit.mojo             # Bidirectional softmax, patch_embed, finite-diff, single-batch overfit
docs/
└── 05-vision-transformer.md  # ViT vs GPT comparison, patchification, [CLS] pooling
```
