# 06 — Modern LLM Production Tricks in Mojo & Metal

> **Goal of this lesson:** Classic GPT-2 suffers from three major scaling bottlenecks: padding waste, rigid positional tables, slow $O(T^2)$ decoding, and narrow 1-token training signal. Learn the six modern techniques implemented here to overcome each one.

---

## 1. Sequence Packing + Document Masking + Prefetching (`data.mojo`, `attention.mojo`)

### The Problem
Documents rarely match `block_size` (`T`). Padding short documents wastes GPU compute on `<pad>` tokens, while concatenating different articles naively lets the start of Article 2 attend to unrelated tokens at the end of Article 1!

### How We Solve It (`--packed true` in `train`)
```text
Packed Buffer (T=8):  [ A0, A1, A2, EOT | B0, B1, EOT | C0 ]
doc_ids[T]:           [  0,  0,  0,   0 |  1,  1,   1 |  2 ]
                                 ^               ^
             doc_causal_softmax_fwd blocks B from seeing A, and C from seeing B!
```
1. **`PackedDataset` (`src/nanogpt/data.mojo`):** Packs multiple documents seamlessly without `<pad>` waste and tracks an integer `doc_ids[B, T]` incremented whenever `eot_token` passes.
2. **`doc_causal_softmax_fwd` / `bwd` (`src/nanogpt/kernels/attention.mojo`):** Adds just one check (`doc_ids[c] == doc_ids[r]`) inside the causal softmax mask (`c <= r`). Attention is still dense and fast on Metal GPU with **zero cross-document contamination**!
3. **`PrefetchLoader` (`src/nanogpt/data.mojo`):** Double-buffered ring (`2` slots `buf_x`, `buf_y`, `buf_d`) prepares the next `(x, y, doc_ids)` batch cleanly ahead of consumption.

---

## 2. Pure-Mojo Byte-Pair Encoding — BPE (`bpe.mojo`)

### The Problem
- **Character tokenization** (`vocab=65`): Sequences become ~4× longer in `T` (making $O(T^2)$ attention 16× slower!).
- **Word tokenization**: Huge vocabulary (`500k+`) and fails on typos/rare words (`<unk>`).

### Core Insight (Sennrich et al. 2015, [arXiv:1508.07909](https://arxiv.org/abs/1508.07909))
Start at UTF-8 bytes (tokens `0..255` — **zero `<unk>` tokens possible**!) and greedily merge the most frequent adjacent pair into a new token ID up to `vocab_size`:

```text
Example corpus: "low lower lowest"
Step 0 (bytes):  l o w _ l o w e r _ l o w e s t
Most frequent:   (l, o) -> 256  [3 times]
Step 1:          [256] w _ [256] w e r _ [256] w e s t
Most frequent:   (256, w) -> 257 ("low")  [3 times]
Result:          Common subwords ("low", "er", "est") become single tokens!
```
`BPETokenizer` ([bpe.mojo](../src/nanogpt/bpe.mojo)) implements `train(text, vocab_size)`, `encode(text)`, `decode(ids)`, `save(path)`, and `load(path)` in 100% pure Mojo!

---

## 3. Rotary Position Embeddings — RoPE (`kernels/rope.mojo`, `--use-rope true`)

### The Problem
GPT-2's learned `wpe[t, :]` table breaks if inference exceeds training length `block_size`, and relies on attention weights learning how `wpe[5]` relates to `wpe[8]`.

### Core Insight (Su et al. 2021, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864))
Instead of **adding** position vectors at the input (`wte + wpe`), **rotate** adjacent channel pairs $(x_{2i}, x_{2i+1})$ inside **Q and K** by an angle proportional to token position $t$:
$$\theta_i(t) = (t + \text{pos\_offset}) \cdot \text{base}^{-2i / d_h}$$
$$\begin{bmatrix} y_0 \\ y_1 \end{bmatrix} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x_0 \\ x_1 \end{bmatrix}$$

**Why rotation is genius:** When computing the attention score dot product $q_m^\top k_n$, rotating $q_m$ by $m\theta$ and $k_n$ by $n\theta$ makes the dot product depend **strictly on their relative distance $(m - n)\theta$**!
- Backward (`_rope_kernel[backward=True]`) simply applies the inverse (transpose) rotation $-\theta$!
- When `GPTConfig.use_rope = True`, `embedding_fwd` skips `wpe`, and `NGPT` checkpoints preserve RoPE via `flags` bit `1`.

---

## 4. $O(T)$ KV Caching (`KVCache`, `GPT.forward_kv_step`, `--kv-cache true`)

### The Problem
Generating `100` tokens naively (`generate_tokens`) re-runs `GPT.forward` over `[t_0..t_{k-1}]` on *every* step — recomputing Key and Value vectors for past tokens 100 times ($O(T^2)$ work per sequence)!

### How `KVCache` Fixes It
Because causal attention only uses past Keys and Values (`j <= t`) and past tokens never change:
```mermaid
flowchart LR
    P["Token at position pos (B=1, T=1)"] --> QKV["Compute q, k_new, v_new ONLY for 1 token!"]
    QKV --> WRITE["Append k_new, v_new into KVCache[layer, :, pos, :]"]
    WRITE --> ATT["_kv_cache_attn_kernel attends q over KCache[0..pos], VCache[0..pos]"]
    ATT --> OUT["Update MLP for 1 row -> Sample next token (O(T) total work!)"]
```
In [model.mojo](../src/nanogpt/model.mojo), `GPT.forward_kv_step(ctx, token_id, pos, cache)` runs single-token matrices (`M = 1`), saving orders of magnitude of FLOPs! If generation exceeds `block_size`, `generate_tokens_kv` rolls a sliding window and refills cleanly.

---

## 5. Speculative Decoding (`speculative.mojo`, `--draft-ckpt`)

### The Problem
Even with KV caching, generating tokens 1-by-1 is **memory-bandwidth bound**: reading `124M` weights from DRAM just to compute `1` token takes almost as long as verifying `4` tokens in parallel!

### Core Insight (Leviathan et al. 2022, [arXiv:2211.17192](https://arxiv.org/abs/2211.17192))
Pair a tiny fast **`draft` model** with the accurate **`target` model**:
1. **Draft:** Tiny `draft` model + `KVCache` guesses $\gamma$ candidate tokens quickly (`x_1 .. x_\gamma`).
2. **Verify in ONE Parallel Pass:** `target.forward` scores `[prompt, x_1 .. x_\gamma]` in a single matrix-multiply batch!
3. **Exact Rejection Sampling:**
   - Accept $x_j$ if $u < \min\!\left(1, \dfrac{p_{\text{target}}(x_j)}{p_{\text{draft}}(x_j)}\right)$.
   - At the first rejected token, resample from the normalized residual distribution $\text{norm}(\max(0, p_{\text{target}} - p_{\text{draft}}))$ and discard later draft guesses.
   - If all $\gamma$ pass, sample 1 bonus token from `target`'s last position!

**Mathematical guarantee:** The accepted token stream has the **exact probability distribution** of `target` alone — zero accuracy degradation!

---

## 6. Multi-Token Prediction — MTP (`mtp.mojo`, `--arch mtp`)

### Core Insight (Gloeckle et al. 2024, [arXiv:2404.19737](https://arxiv.org/abs/2404.19737))
Predicting only the single next token $t+1$ rewards short-sighted surface patterns ("the ___" $\to$ "man"). **MTP** attaches `mtp_n` parallel Transformer heads on top of the shared `GPT` trunk (with RoPE) so every step must plan ahead for $t+1, t+2, \dots, t+\text{mtp\_n}$ simultaneously:

$$\mathcal{L}_{\text{MTP}} = \frac{1}{\text{mtp\_n}} \sum_{k=1}^{\text{mtp\_n}} \mathcal{L}_{\text{CE}}(\text{logits}_k, \text{targets}_{t+k})$$

Try it live:
```bash
pixi run mojo -I src src/nanogpt/cli.mojo train --arch mtp --mtp-n 4 --max-iters 200 --block-size 64
```

---

**Next Lesson:** [07 — Attention Variants & Model Zoo + Benchmarks](07-architectures-and-attention.md) → explore all 5 Attention Variants and 7 Neural Network Architectures on Metal GPU!
