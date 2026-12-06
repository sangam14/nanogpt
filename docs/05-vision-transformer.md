# 05 — Vision Transformer (ViT) in Mojo

`src/nanogpt/vit.mojo` adapts the GPT Transformer stack to image classification on CIFAR-10 (`32×32` RGB, 10 classes) by changing **only the input/output adapters and attention mask** while reusing every core Transformer block and Metal kernel.

## GPT vs. ViT Side-by-Side

| Component | `GPT` ([model.mojo](../src/nanogpt/model.mojo)) | `ViT` ([vit.mojo](../src/nanogpt/vit.mojo)) |
|---|---|---|
| **Input** | Token IDs `[B, T]` → `wte + wpe` | Images `[B, 32, 32, 3]` → `patchify_fwd` (`4×4` patches) → `patch_proj` + `[CLS]` + `pos_embed` (`seq_len = 65`) |
| **Attention Mask** | Causal (`causal_softmax_fwd`, future masked) | Bidirectional (`softmax_fwd`, every patch attends to all patches + `[CLS]`) |
| **Transformer Blocks** | `BlockTensors` + `BlockActivations` (Pre-LN, GELU MLP, Philox dropout) | Identical `BlockTensors` + `BlockActivations` |
| **Output Head** | All `T` tokens → tied `wte^T` (`[B*T, vocab_size]`) | `[CLS]` token (`index 0`) → `head_w^T + head_b` (`[B, num_classes]`) |

## Patchification & `[CLS]` Pooling ([patch_embed.mojo](../src/nanogpt/kernels/patch_embed.mojo))

For a `32×32×3` image with `patch_size = 4`:
1. **`patchify_fwd`**: Rearranges `[B, 32, 32, 3]` into `N = 8 × 8 = 64` flattened patches of `4 × 4 × 3 = 48` floats (`[B * 64, 48]`).
2. **Linear projection**: `patch_proj = patches @ patch_w^T + patch_b` (`[B * 64, C]`).
3. **`cls_pos_add_fwd`**: Prepends the learnable `cls_token[1, C]` at position `0` and adds `pos_embed[65, C]`, producing `[B * 65, C]`.
4. **`cls_pool_fwd`**: After the final `layernorm_fwd`, extracts position `0` of each sequence (`[B, C]`) and projects to 10 CIFAR-10 class logits.
