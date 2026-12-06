# 01 — Architecture & Data Flow: How LLMs Work Without Autograd

> **Goal of this lesson:** Understand how a complete GPT Transformer executes both its forward prediction and backward gradient pass directly on Metal GPU buffers — **with zero autograd framework and zero runtime memory allocations.**

---

## 1. The Big Idea: Explicit State Instead of an Autograd Tape

In PyTorch, calling `loss.backward()` replays a dynamically recorded **autograd tape** that allocates intermediate tensors on the fly. While convenient, that hides what is actually stored in memory and makes GPU allocation behavior harder to reason about.

In this repository, `GPT` ([model.mojo](../src/nanogpt/model.mojo)) pre-allocates **three static GPU structures** once when you call `GPT.create(ctx, cfg, batch_size, seq_len)`:

1. **`params: GPTParameters`** — The learnable weights living permanently on Metal GPU.
2. **`grads: GPTParameters`** — Exact mirror buffers holding `dL / dparam`, zeroed before each step (`zero_grad`) and read by AdamW.
3. **`blocks_act: List[BlockActivations]` + scratch buffers** — Only the forward values mathematically needed by the chain rule during `backward()` (`ln1_out`, `q`, `k`, `v`, `att_probs`, `mlp_fc`, `mlp_gelu`, dropout masks). Transient scratch tensors (`qkv`, `att_scores`, `proj_out`, etc.) are shared across all layers!

And for the final vocabulary logits (`[B * T, V]`, the largest tensor in small-context language models), `cross_entropy_fwd_bwd_inplace` **overwrites `logits` in place with `dlogits`** so we don't allocate a second `[B * T, V]` gradient matrix.

**Key takeaway:** Once `GPT.create(...)` finishes, **every training iteration allocates zero bytes of Metal GPU memory.**

---

## 2. Visual Data Flow & Layer Anatomy

Let's follow a batch of token IDs `idx` through the model:

```mermaid
flowchart TD
    IDX["idx [B, T] (int32 token IDs)"] --> EMB["embedding_fwd: wte[V,C] + wpe[T,C] -> x_embed [BT, C]"]
    EMB --> DROP0["dropout_fwd (stateless Philox-2x32) -> [BT, C]"]
    DROP0 --> BLOCK_0["Transformer Block l = 0 .. n_layer - 1"]
    subgraph BLOCK_0["Pre-Norm Transformer Block"]
        direction TB
        XIN["x_in [BT, C]"] --> LN1["layernorm_fwd -> ln1_out [BT, C]"]
        LN1 --> QKV["c_attn (matmul_nt): x @ W_qkv^T + b -> [BT, 3C]"]
        QKV --> SPLIT["_qkv_split_kernel -> Q, K, V [B*H, T, hs]"]
        SPLIT --> ROPE["Optional: rope_fwd(Q, K) if use_rope"]
        ROPE --> ATT["scores = (Q @ K^T) / sqrt(hs) -> causal_softmax_fwd -> probs @ V"]
        ATT --> MERGE["_heads_merge_kernel -> att_out [BT, C]"]
        MERGE --> CPROJ["c_proj + dropout + residual (+ x_in) -> resid1 [BT, C]"]
        CPROJ --> LN2["layernorm_fwd -> ln2_out [BT, C]"]
        LN2 --> MLP["mlp_fc [BT, 4C] -> gelu_fwd -> mlp_proj [BT, C] + dropout + residual (+ resid1)"]
    end
    BLOCK_0 --> LNF["Final layernorm_fwd -> ln_f_out [BT, C]"]
    LNF --> HEAD["Weight-Tied LM Head: ln_f_out @ wte^T -> logits [BT, V]"]
    HEAD --> LOSS["cross_entropy_fwd_bwd_inplace -> scalar loss + dlogits [BT, V]"]
```

---

## 3. Concrete Shape Walkthrough (`B=2, T=4, C=16, H=2, V=65`)

Tracking shapes is the #1 way to never get lost in Transformer code. Suppose:
- `B = 2` sequences per batch
- `T = 4` tokens per sequence $\implies BT = B \cdot T = 8$ token rows
- `C = 16` embedding channels, `H = 2` heads $\implies hs = C / H = 8$ floats per head
- `V = 65` vocabulary size (TinyShakespeare characters)

Watch every tensor transform in layer `l`:

| Stage | Operation | Input Shape | Weight Shape | Output Shape | Why That Shape? |
|---|---|---|---|---|---|
| 1. Embed | `wte[idx] + wpe[t]` | `idx[2, 4]` | `wte[65, 16]`, `wpe[4, 16]` | `[8, 16]` | Flattened `[B*T, C]` lets every linear layer run as a 2D GEMM. |
| 2. LN1 | Normalize each token | `[8, 16]` | `ln1_w[16]`, `ln1_b[16]` | `[8, 16]` | Normalizes across the `16` channels independently per token. |
| 3. QKV Proj | One fused matmul | `[8, 16]` | `c_attn_w[48, 16]` | `[8, 48]` | Computes `Q`, `K`, `V` (`3 * 16 = 48`) in one fast matrix multiply! |
| 4. Split Heads | Rearrange for attention | `[8, 48]` | — | `Q, K, V: [4, 4, 8]` | `B*H = 2*2 = 4` independent attention heads, each `[T=4, hs=8]`. |
| 5. Scores | Batched `Q @ K^T` | `[4, 4, 8]` | — | `[4, 4, 4]` | For each head, `T×T = 4×4` pairwise affinity scores. |
| 6. Causal Softmax | Mask `j > i` & normalize | `[4, 4, 4]` | — | `[4, 4, 4]` | Future tokens get probability `0` so the model cannot cheat. |
| 7. Context | Batched `probs @ V` | `[4, 4, 4]`, `[4, 4, 8]` | — | `[4, 4, 8]` | Weighted blend of value vectors for each query token. |
| 8. Merge + Proj | Concatenate heads & mix | `[4, 4, 8]` $\to$ `[8, 16]` | `c_proj_w[16, 16]` | `[8, 16]` | Lets heads share information, then adds skip connection `+ x_in`. |
| 9. FFN / MLP | Expand `4×`, GELU, project back | `[8, 16]` | `mlp_fc_w[64, 16]`, `mlp_proj_w[16, 64]` | `[8, 16]` | Per-token "thinking" capacity (`4 * C = 64`), then `+ resid1`. |
| 10. LM Head | Score every next token | `[8, 16]` | `wte[65, 16]` | `[8, 65]` | Dot product with all `65` vocabulary embeddings. |

### Why Pre-Norm (`LN -> Sublayer -> + Residual`)?
Notice LayerNorm happens **before** Attention and **before** MLP, leaving a clean identity highway (`x_in + att_out + mlp_out`) straight from the embeddings to the final LayerNorm. During `backward()`, gradients flow directly down this highway (`add_inplace(ctx, dx, ...)`), preventing vanishing gradients in deep networks!

---

## 4. Why Weight Tying (`wte` ↔ LM Head) Works Twice in Backward

Look at the two ends of the network:
- **Start:** Input token `tok` looks up row `wte[tok, :]` (`embedding_fwd`).
- **End:** Output feature `ln_f_out[r, :]` takes dot products against **the same matrix** `wte` (`logits = ln_f_out @ wte^T`). Tokens that look alike as inputs tend to behave alike as next-token predictions!

Because `wte` appears in **two places** in the forward graph, multivariable calculus requires adding both gradient contributions:
1. First, in the LM head backward: `dwte = dlogits^T @ ln_f_out` (overwriting `dwte`).
2. Last, at the very bottom of `backward()`: `embedding_bwd` **adds** `+= dout[bt, c]` into `dwte[idx[bt], c]`.

Forgetting `+=` on the second contribution would erase the LM head's gradients!

---

## 5. File-by-File Map (nanoGPT → Pure Mojo + Metal)

| Component | File | Responsibility |
|---|---|---|
| Dataset Prep | [data/shakespeare_char/prepare.py](../data/shakespeare_char/prepare.py), [data/gpt2/prepare.py](../data/gpt2/prepare.py), [data/cifar10/prepare.py](../data/cifar10/prepare.py) | Prepares real `.bin` datasets on demand (no binaries stored in git) |
| Configs | [config.mojo](../src/nanogpt/config.mojo) | `GPTConfig`, `ViTConfig`, & `TrainConfig` hyperparameters |
| GPU Tensor | [tensor.mojo](../src/nanogpt/tensor.mojo) | `GpuTensor` wrapping Metal `DeviceBuffer[DType.float32]` |
| GPT Transformer | [model.mojo](../src/nanogpt/model.mojo) | `GPT`, `KVCache`, `GPTParameters`, `BlockActivations`, forward/backward |
| Vision Transformer | [vit.mojo](../src/nanogpt/vit.mojo) | `ViT` image classifier reusing Transformer blocks & Metal kernels |
| Unified CLI | [cli.mojo](../src/nanogpt/cli.mojo), [cli_args.mojo](../src/nanogpt/cli_args.mojo) | Single dispatcher (`train`, `eval`, `sample`, `bench`) + arg validation |
| Training & Eval | [train.mojo](../src/nanogpt/train.mojo), [train_vit.mojo](../src/nanogpt/train_vit.mojo), [train_mtp.mojo](../src/nanogpt/train_mtp.mojo) | Training loops, cosine LR, gradient clipping, packing, DDPM noising |
| Sampling & Timing | [sample.mojo](../src/nanogpt/sample.mojo), [speculative.mojo](../src/nanogpt/speculative.mojo), [bench.mojo](../src/nanogpt/bench.mojo) | Autoregressive / KV-cache / speculative decoding & real-data benchmarks |
| Modern Extensions | [bpe.mojo](../src/nanogpt/bpe.mojo), [mtp.mojo](../src/nanogpt/mtp.mojo), [checkpoint.mojo](../src/nanogpt/checkpoint.mojo) | Pure-Mojo BPE tokenizer, Multi-Token Prediction, `NGPT` v1/v2 I/O |
| Model Zoo & Attention | [architectures/](../src/nanogpt/architectures/__init__.mojo), [attention_variants.mojo](../src/nanogpt/kernels/attention_variants.mojo) | `MLP-Mixer`, `RNN`, `LSTM`, `ResNet`, `DiT`, `MoE`, `Mamba` + 5 attention variants |
| GPT-2 Interop | [export_gpt2.py](../scripts/export_gpt2.py), [tokenize.py](../scripts/tokenize.py) | Exports HuggingFace GPT-2 weights to `NGPT` format |

---

## Check Your Understanding
1. **Q:** Why can `GPT.backward()` compute every gradient without calling `forward()` again?  
   *A:* Every nonlinear intermediate needed for derivatives (`ln1_out`, `q`, `k`, `v`, `att_probs`, `mlp_fc`, `mlp_gelu`, dropout masks) was saved inside `blocks_act[l]` during `forward()`.
2. **Q:** Why does `GPT.forward()` accept `logits` overwrite via `cross_entropy_fwd_bwd_inplace`?  
   *A:* Both `logits` and `dlogits` have size `B * T * V`; overwriting in place saves an entire large GPU buffer, and `logits` is never needed again once `dlogits` is computed.

**Next Lesson:** [02 — Metal GPU Programming in Mojo](02-metal-gpu-mojo.md) → see how these matrix multiplies, reductions, and embeddings actually run across hundreds of Apple Silicon GPU cores!
