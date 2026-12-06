# 05 — Vision Transformer (`ViT`): Treating Images as Sequences

> **Goal of this lesson:** See how **Dosovitskiy et al. (2020, "An Image is Worth 16×16 Words")** adapts a text Transformer to recognize CIFAR-10 images by changing **only the input/output adapters and attention mask** — reusing every core Transformer block and Metal kernel unchanged!

---

## 1. The Core Insight: An Image as a "Sentence" of Patches

Why not feed raw pixels of a `32 × 32` image (`1,024` pixels) one by one into self-attention? Because attention cost is $O(T^2)$: `1,024²` is over 1 million pairs per head per image!

Instead, `ViT` ([vit.mojo](../src/nanogpt/vit.mojo)) slices each `32 × 32 × 3` RGB image into a grid of non-overlapping **`4 × 4` patches**:
- Grid size: $(32 / 4) \times (32 / 4) = 8 \times 8 = 64$ patches.
- Elements per patch: $4 \times 4 \times 3 = 48$ float32 pixel values.
- Linearly projecting each `48`-dim patch into `n_embd` channels turns the image into **`64` visual "tokens"** — a short sequence just like 64 characters of text!

---

## 2. GPT vs. ViT Architecture Comparison

```mermaid
flowchart LR
    subgraph TEXT["GPT Language Model"]
        T1["Token IDs [B, T]"] --> T2["wte + wpe Embeddings"] --> T3["Transformer Blocks<br/>(CAUSAL Mask: j <= i)"] --> T4["Predict Next Token at ALL T steps"]
    end
    subgraph VISION["Vision Transformer (ViT)"]
        V1["RGB Image [B, 32, 32, 3]"] --> V2["4x4 Patches -> patch_proj<br/>+ Prepend [CLS] + pos_embed"] --> V3["Same Transformer Blocks!<br/>(BIDIRECTIONAL: all 65 attend)"] --> V4["Take ONLY [CLS] index 0<br/>-> 10 CIFAR-10 Class Logits"]
    end
```

| Component | `GPT` ([model.mojo](../src/nanogpt/model.mojo)) | `ViT` ([vit.mojo](../src/nanogpt/vit.mojo)) |
|---|---|---|
| **Input Adapter** | Discrete integer IDs $\to$ table lookup `wte[tok] + wpe[t]` | Continuous images $\to$ `patchify_fwd` + linear `patch_proj` + `[CLS]` + `pos_embed` |
| **Sequence Length** | `T` (e.g. `128`) | `seq_len = 1 + (img_size / patch_size)² = 1 + 64 = 65` |
| **Attention Mask** | Causal (`causal_softmax_fwd`): patch/word `i` ignores `j > i` | Bidirectional (`softmax_fwd`): **every patch sees the whole image simultaneously!** |
| **Transformer Stack** | `BlockTensors` + `BlockActivations` | Reused verbatim! Same Metal kernels (`layernorm`, `matmul`, `gelu`, `dropout`) |
| **Output Head** | All `T` rows $\to$ tied `wte^T` (`[BT, vocab_size]`) | Position `0` (`[CLS]` summary token) $\to$ `head_w^T + head_b` (`[B, 10]`) |

---

## 3. Step-by-Step Shape & Kernel Trace (`B=32`, CIFAR-10)

Inside [kernels/patch_embed.mojo](../src/nanogpt/kernels/patch_embed.mojo), four dedicated forward/backward GPU kernels bridge images and sequences:

1. **Patchification (`patchify_fwd` / `patchify_bwd`):**
   - Rearranges contiguous `[B, 32, 32, 3]` image bytes (normalized to `[-1, 1]` by `ImageDataset`) into `[B * 64, 48]`.
   - Backward (`patchify_bwd`) is only needed if backpropagating to raw pixels (used inside **DiT**, whereas ViT terminates at `patch_w`, `patch_b`).
2. **Linear Patch Embedding (`matmul_nt` + `add_bias_fwd`):**
   - Multiplies `[B * 64, 48]` by `patch_w[C, 48]^T` + `patch_b[C]` $\to$ `[B * 64, C]`.
3. **Prepend `[CLS]` + Positional Embedding (`cls_pos_add_fwd` / `cls_pos_add_bwd`):**
   - Why a `[CLS]` token? Unlike images where every corner should contribute equally to classification ("is this a frog or airplane?"), picking patch `#37` as the classifier would be spatially biased.
   - Instead, index `0` gets a learned blank summary token `cls_token[1, C]`, patches occupy indices `1..64`, and learned `pos_embed[65, C]` gives spatial 2D grid coordinates to all `65` slots $\to$ `[B * 65, C]`.
   - In backward (`cls_pos_add_bwd`), gradients from index `0` across all `B` images sum into `d_cls_token`, while indices `1..64` flow into `d_patch_proj`.
4. **`[CLS]` Pooling & Classification Head (`cls_pool_fwd` / `cls_pool_bwd`):**
   - After `n_layer` bidirectional Transformer blocks and final LayerNorm, `cls_pool_fwd` extracts row `b * 65 + 0` for each image (`[B, C]`), followed by linear projection to `[B, 10]` logits and `cross_entropy_fwd_bwd_inplace`.

---

## 4. Try Training & Inspecting Predictions Yourself!

Prepare CIFAR-10 and train ViT via the unified CLI (`train_vit.mojo` also supports `--arch mixer|resnet|dit` covered in Lesson 07):

```bash
python3 data/cifar10/prepare.py

pixi run mojo -I src src/nanogpt/cli.mojo train \
  --arch vit --data-dir data/cifar10 \
  --max-iters 500 --batch-size 32 \
  --eval-interval 100 --predict 8
```

With `--predict 8`, after training finishes, `ViT.predict_probs` evaluates real test images and prints the predicted class, softmax confidence, and actual label (`OK` / `MISS`).

---

**Next Lesson:** [06 — Modern LLM Production Tricks](06-modern-llm-features.md) → learn how Sequence Packing, BPE, RoPE, KV Caching, Speculative Decoding, and Multi-Token Prediction scale real LLMs!
