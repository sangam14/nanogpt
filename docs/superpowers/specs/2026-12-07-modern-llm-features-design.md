# Modern LLM Features in Pure Mojo (Apple Silicon Metal) — Design

## 1. Intent & Why
Extend the pure-Mojo Apple Silicon Metal `nanoGPT` codebase with six foundational modern LLM techniques—each implemented from scratch in Mojo (with Metal GPU kernels where compute-bound), verified by unit/parity tests, and documented in `docs/06-modern-llm-features.md`.

## 2. Features & Architecture

### 2.1 Optimized Dataloading (`src/nanogpt/data.mojo`)
- **Sequence Packing (`PackedDataset`)**:
  - Concatenates variable-length token sequences separated by `eot_token`, slicing fixed-length `block_size` chunks with zero padding waste, and tracks document boundaries (`doc_ids[B, T]`).
  - Wires `doc_ids` into a document-masked causal softmax kernel (`doc_causal_softmax_fwd`/`bwd` in `kernels/attention.mojo`) so tokens only attend to earlier tokens in the *same* document (`doc_ids[b, row] == doc_ids[b, col] and col <= row`).
- **Producer-Consumer Asynchronous Dataloading (`PrefetchLoader`)**:
  - Background/double-buffered prefetch queue (using Mojo's `std.sys.info` / worker or asynchronous double-buffered host-staging + pre-uploaded `DeviceBuffer` slots) that prepares the next `(x, y)` batch while the Metal GPU executes the current step. *(Note: if Mojo 1.2's stdlib thread/async primitives have constraints with `DeviceContext`, the loader uses a producer-consumer ring buffer on CPU threads feeding pinned/pre-allocated GPU staging buffers.)*

### 2.2 Byte-Pair Encoding (`src/nanogpt/bpe.mojo`)
- Pure-Mojo implementation of Sennrich et al. (2015, arXiv:1508.07909):
  - `BPETokenizer.train(text: String, vocab_size: Int) -> BPETokenizer`: Starts from 256 byte tokens, iteratively counts adjacent pair frequencies, and merges the most frequent pair up to `vocab_size`.
  - `encode(text: String) -> List[Int32]` and `decode(ids: List[Int32]) -> String`.
  - `save(path)` / `load(path)` so `train.mojo` and `sample.mojo` can use pure-Mojo BPE without Python.

### 2.3 RoPE — Rotary Position Embeddings (`src/nanogpt/kernels/rope.mojo`, `config.mojo`, `model.mojo`)
- Su et al. (2021, arXiv:2104.09864):
  - `GPTConfig` adds `use_rope: Bool = False` and `rope_theta: Float32 = 10000.0`.
  - Metal GPU kernels `rope_fwd` and `rope_bwd` rotate `(q, k)` pairs `(2i, 2i+1)` in-place across `[B*n_head, T, hs]` using $\theta_i = \text{base}^{-2i/hs}$ and position offset `pos_offset` (so RoPE also works seamlessly with KV-cached incremental decoding!).
  - When `use_rope=True`, `embedding_fwd`/`bwd` skips adding `wpe`.

### 2.4 KV Caching (`src/nanogpt/model.mojo`, `src/nanogpt/sample.mojo`)
- Incremental decoding cache (`KVCache` per layer: `k_cache[n_layer, 1, n_head, block_size, hs]`, `v_cache[n_layer, 1, n_head, block_size, hs]`, `cur_len: Int`):
  - `GPT.forward_step(ctx, token_id: Int32, pos: Int, mut cache: KVCache) -> List[Float32]` (or `forward_prefill` + `forward_decode_step`): computes `Q, K, V` for only the new token(s), appends `K, V` into the cache at `pos`, attends over `0..pos`, and returns the new logits `[vocab_size]`.
  - `sample.mojo` uses `--kv-cache` (or uses `KVCache` by default when `batch_size=1`) to turn `O(T²)` generation into `O(T)` per token.

### 2.5 Speculative Decoding (`src/nanogpt/speculative.mojo`, `sample.mojo`)
- Leviathan et al. (2022, arXiv:2211.17192):
  - `speculative_generate(ctx, mut target: GPT, mut draft: GPT, prompt, max_new_tokens, gamma: Int, temperature, top_k, seed)`:
    1. Draft model generates `gamma` (e.g. 4) candidate tokens autoregressively using its `KVCache`.
    2. Target model evaluates all `gamma` draft tokens in **one** batched forward pass.
    3. Rejection sampling accepts prefix tokens where $u < \min(1, p_{\text{target}}(x) / p_{\text{draft}}(x))$; on first rejection, samples from normalized $\max(0, p_{\text{target}} - p_{\text{draft}})$ and rolls back both KV caches to the accepted length.
  - Verifies exact distribution equivalence (with `temperature=0` greedy, output is bit-for-bit identical to target-only greedy decoding!).

### 2.6 Multi-Token Prediction — MTP (`src/nanogpt/model.mojo`, `src/nanogpt/train_mtp.mojo`)
- Gloeckle et al. (2024, arXiv:2404.19737):
  - `GPTConfig` adds `mtp_n: Int = 1` (number of future tokens predicted per position; `1` = standard next-token prediction).
  - For `mtp_n > 1`, `GPT` adds `mtp_n - 1` independent causal Transformer heads (each reusing `BlockTensors` + `BlockActivations`, matching Gloeckle et al. 2024) operating in parallel on the shared trunk output `res2`, followed by `ln_f` and the tied `wte` LM head, computing:
    $$\mathcal{L}_{\text{MTP}} = \frac{1}{\text{mtp\_n}} \sum_{k=1}^{\text{mtp\_n}} \mathcal{L}_{\text{CE}}(\text{logits}_k, \text{targets}_{t+k})$$
  - `train_mtp.mojo` trains a tiny/small GPT with `--mtp-n 4` on `shakespeare_char` and logs the combined MTP loss.

## 3. Verification & Documentation
- Dedicated test suites:
  - `tests/test_dataloader_bpe.mojo`: Sequence packing, `PrefetchLoader` producer-consumer batch parity, and `BPETokenizer` train/encode/decode/save/load round-trip.
  - `tests/test_rope_kv_spec.mojo`: `rope_fwd`/`bwd` CPU parity + finite-diff check in `GPT`, `KVCache` exact logits parity vs full-sequence `GPT.forward`, and speculative decoding (`gamma=4`) greedy parity vs target-only decoding.
  - `tests/test_mtp.mojo`: `GPT` with `mtp_n=3` finite-diff gradient check + 50-step overfit test.
- Documentation: `docs/06-modern-llm-features.md` + `README.md` examples.
