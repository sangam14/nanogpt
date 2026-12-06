# 06 — Modern LLM Features in Mojo & Metal

This guide documents the six modern LLM extensions built on top of the core `nanoGPT` stack.

## 1. Optimized Dataloading (`data.mojo`, `kernels/attention.mojo`)
- **Sequence Packing (`PackedDataset`)**: Packs variable-length documents separated by `eot_token` contiguously into `block_size` chunks with zero padding waste, emitting `doc_ids[B, T]`.
- **Document-Masked Causal Attention (`doc_causal_softmax_fwd`/`bwd`)**: When `doc_ids` is passed to `GPT.forward()`, attention masks out both future tokens (`c > r`) and cross-document tokens (`doc_ids[b, c] != doc_ids[b, r]`).
- **Double-Buffered Prefetching (`PrefetchLoader`)**: Maintains two pre-assembled `(x, y, doc_ids)` batch slots so the next batch is prepared while the Metal GPU executes the current step.

## 2. Pure-Mojo Byte-Pair Encoding (`bpe.mojo`)
Implements byte-level BPE (Sennrich et al. 2015, arXiv:1508.07909):
- `BPETokenizer.train(text, vocab_size)` initializes 256 byte tokens and iteratively merges the most frequent adjacent pair up to `vocab_size`.
- `encode(text)`, `decode(ids)`, `save(path)`, and `load(path)` run in pure Mojo without Python.

## 3. Rotary Position Embeddings — RoPE (`kernels/rope.mojo`, `model.mojo`)
Implements RoPE (Su et al. 2021, arXiv:2104.09864) when `GPTConfig.use_rope = True`:
- Rotates adjacent channel pairs $(x_{2i}, x_{2i+1})$ of `Q` and `K` by $\theta = (t + \text{pos\_offset}) \cdot \text{base}^{-2i / d_h}$ on Metal GPU (`rope_fwd` / `rope_bwd`).
- Skips learned `wpe` embeddings in `embedding_fwd`/`bwd` so relative positions generalize cleanly and work seamlessly with `KVCache` via `pos_offset`.

## 4. KV Caching (`KVCache`, `GPT.forward_kv_step`, `sample.mojo`)
- `KVCache` stores `[n_head, block_size, hs]` Key and Value tensors per layer on the Metal GPU.
- `GPT.forward_kv_step(ctx, token_id, pos, cache)` computes only the single new token (`B=1, T=1`), appends `K, V` at `pos`, and attends over `0..pos` via `_kv_cache_attn_kernel`, reducing autoregressive generation from $O(T^2)$ to $O(T)$ per token.

## 5. Speculative Decoding (`speculative.mojo`)
Implements Leviathan et al. (2022, arXiv:2211.17192):
1. A small `draft` model proposes `gamma` tokens autoregressively using its `KVCache`.
2. The `target` model verifies all `gamma` tokens in **one** batched `target.forward()` call.
3. Exact rejection sampling ($u < \min(1, p_{\text{target}}(x) / p_{\text{draft}}(x))$) and residual resampling ($\text{norm}(\max(0, p_{\text{target}} - p_{\text{draft}}))$) guarantee the exact target distribution.

## 6. Multi-Token Prediction — MTP (`mtp.mojo`, `train_mtp.mojo`)
Implements Gloeckle et al. (2024, arXiv:2404.19737):
- `MTPModel` pairs a shared `GPT` trunk with `mtp_n - 1` parallel causal Transformer heads (`BlockTensors` + `BlockActivations`) predicting offsets $t+1, t+2, \dots, t+\text{mtp\_n}$ simultaneously through the shared `ln_f` and tied `wte` LM head:
  $$\mathcal{L}_{\text{MTP}} = \frac{1}{\text{mtp\_n}} \sum_{k=1}^{\text{mtp\_n}} \mathcal{L}_{\text{CE}}(\text{logits}_k, \text{targets}_{t+k})$$
