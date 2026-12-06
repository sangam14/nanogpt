# 01 — Architecture & Data Flow

This repository is a from-scratch rewrite of [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) in **Mojo**, executing all tensor math on Apple Silicon's **Metal GPU** without PyTorch or high-level graph frameworks.

## File-by-File Map (nanoGPT → Mojo)

| `karpathy/nanoGPT` | `nanogpt` (Mojo + Metal) | Responsibility |
|---|---|---|
| `data/shakespeare_char/prepare.py` | [prepare.py](../data/shakespeare_char/prepare.py) | Downloads TinyShakespeare, writes `train.bin`, `val.bin` (`uint16`), `meta.json` |
| `data/openwebtext/prepare.py` | [prepare.py](../data/gpt2/prepare.py) | Offline `tiktoken` GPT-2 BPE binary dataset prep |
| — | [prepare.py](../data/cifar10/prepare.py) | Exports HuggingFace `uoft-cs/cifar10` to binary images & labels for ViT |
| `model.py` (`GPTConfig`) | [config.mojo](../src/nanogpt/config.mojo) | `GPTConfig`, `ViTConfig`, & `TrainConfig` hyperparameters |
| PyTorch `Tensor` | [tensor.mojo](../src/nanogpt/tensor.mojo) | `GpuTensor` wrapping Metal `DeviceBuffer[DType.float32]` |
| `model.py` (`GPT`) | [model.mojo](../src/nanogpt/model.mojo) | `GPTParameters`, `BlockActivations`, explicit `forward()` & `backward()` |
| — | [vit.mojo](../src/nanogpt/vit.mojo) | `ViT` image classifier reusing `BlockTensors`, `BlockActivations`, & kernels |
| — | [cli.mojo](../src/nanogpt/cli.mojo), [cli_args.mojo](../src/nanogpt/cli_args.mojo) | Unified CLI dispatcher (`train`, `eval`, `sample`, `bench`) + shared arg/data helpers |
| `train.py` | [train.mojo](../src/nanogpt/train.mojo) | `AdamWState`, cosine LR, `--packed`/`--use-rope`, routing LM/Vision `--arch` |
| — | [train_vit.mojo](../src/nanogpt/train_vit.mojo), [train_mtp.mojo](../src/nanogpt/train_mtp.mojo) | CIFAR-10 Vision (`vit`, `mixer`, `resnet`, `dit`) & MTP+RoPE trainers |
| `sample.py` | [sample.mojo](../src/nanogpt/sample.mojo), [speculative.mojo](../src/nanogpt/speculative.mojo) | Autoregressive generation (KV cache, temperature, top-k, speculative decoding) |
| `bench.py` | [bench.mojo](../src/nanogpt/bench.mojo), [bench_architectures.mojo](../src/nanogpt/bench_architectures.mojo) | Metal GPU step timing (`ms/step`, `tok/s`, `img/s`) on real prepared datasets |
| — | [architectures/](../src/nanogpt/architectures/__init__.mojo), [attention_variants.mojo](../src/nanogpt/kernels/attention_variants.mojo) | `MLP-Mixer`, `RNN`, `LSTM`, `ResNet`, `DiT`, `MoE`, `Mamba` + `GQA/Cross/Sparse/Linear/MLA` |
| `GPT2.from_pretrained` | [export_gpt2.py](../scripts/export_gpt2.py) | Exports HuggingFace GPT-2 weights to `NGPT` binary format |

## Transformer Data Flow & Tensor Shapes

Let `B` = batch size, `T` = sequence length (`T <= block_size`), `C` = `n_embd`, `H` = `n_head`, `hs = C / H` (head size), `V` = `vocab_size`.

```mermaid
flowchart TD
    IDX["idx [B, T] (int32)"] --> EMB["embedding_fwd: wte[V,C] + wpe[T,C] -> [B*T, C]"]
    EMB --> DROP0["dropout_fwd (Philox-2x32)"]
    DROP0 --> BLOCK_0["Transformer Block x n_layer"]
    subgraph BLOCK_0["Transformer Block (Pre-Norm)"]
        direction TB
        LN1["layernorm_fwd -> [B*T, C]"] --> QKV["c_attn: matmul_nt -> [B*T, 3*C]"]
        QKV --> SPLIT["_qkv_split_kernel -> Q, K, V [B*H, T, hs]"]
        SPLIT --> ATT["scores = Q @ K^T -> causal_softmax_fwd -> dropout_fwd -> probs @ V"]
        ATT --> MERGE["_heads_merge_kernel -> [B*T, C]"]
        MERGE --> CPROJ["c_proj + dropout + residual add -> res1 [B*T, C]"]
        CPROJ --> LN2["layernorm_fwd -> [B*T, C]"]
        LN2 --> MLP["mlp_fc [B*T, 4C] -> gelu_fwd -> mlp_proj [B*T, C] + dropout + residual -> res2"]
    end
    BLOCK_0 --> LNF["Final layernorm_fwd -> ln_f_out [B*T, C]"]
    LNF --> HEAD["Tied LM Head: ln_f_out @ wte^T -> logits [B*T, V]"]
    HEAD --> LOSS["cross_entropy_fwd_bwd -> scalar loss + dlogits [B*T, V]"]
```

## Why Explicit Forward & Backward (No Autograd Tape)

Instead of building a dynamic autograd graph per step, `GPT` pre-allocates:
1. `params: GPTParameters` — all weights on the Metal GPU.
2. `grads: GPTParameters` — matching gradient buffers on the Metal GPU.
3. `blocks_act: List[BlockActivations]` — per-layer intermediates needed in `backward()` (`ln1_out`, `q`, `k`, `v`, `att_probs`, `mlp_fc`, `mlp_gelu`, dropout masks), while transient intermediates (`qkv`, `att_scores`, `att_out_heads`, `proj_out`, `mlp_proj`) live as single shared scratch buffers on `GPT` / `ViT`.
4. `logits` — shared in-place for `cross_entropy_fwd_bwd_inplace`, which overwrites `logits` with `dlogits` directly without extra `[B*T, V]` allocations.

During training, **zero GPU memory is allocated inside the inner step loop**. Every forward intermediate needed for the chain rule is already sitting in `blocks_act[l]`, and `GPT.backward()` walks the layers in reverse (`n_layer - 1` down to `0`).

## Weight Tying (`wte` ↔ `lm_head`)

Just like GPT-2 and `nanoGPT`, the input token embedding matrix `wte[V, C]` is reused as the output projection matrix (`logits = ln_f_out @ wte^T`). During `backward()`:
1. The LM head accumulates `dlogits^T @ ln_f_out` into `grads.wte` via `matmul_tn(..., accumulate=True)`.
2. `embedding_bwd` then accumulates the input embedding gradients into the same `grads.wte` buffer.
