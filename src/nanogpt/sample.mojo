"""Autoregressive text/token sampling CLI for nanoGPT on Apple Silicon Metal."""

from std.math import exp
from std.sys import argv
from max.gpu.host import DeviceContext
from nanogpt.data import CharTokenizer
from nanogpt.model import GPT, KVCache
from nanogpt.checkpoint import load_checkpoint


def _lcg_u01(mut state: UInt64) -> Float32:
    state = state * 6364136223846793005 + 1442695040888963407
    return Float32((state >> 11) & 0x1FFFFF) / Float32(2097152.0)


def _sample_next_token(
    logits_row: List[Float32],
    offset: Int,
    vocab_size: Int,
    temperature: Float32,
    top_k: Int,
    mut rng: UInt64,
) -> Int32:
    """Apply temperature + top-k filtering and sample one token ID."""
    if temperature <= 0.0:
        var best_i = 0
        var best_v = logits_row[offset]
        for v in range(1, vocab_size):
            if logits_row[offset + v] > best_v:
                best_v = logits_row[offset + v]
                best_i = v
        return Int32(best_i)

    var scaled = List[Float32](capacity=vocab_size)
    for v in range(vocab_size):
        scaled.append(logits_row[offset + v] / temperature)

    # Top-k threshold: find k-th largest value if 0 < top_k < vocab_size
    var cutoff = Float32(-1e30)
    if top_k > 0 and top_k < vocab_size:
        var top_vals = List[Float32](capacity=top_k)
        for v in range(vocab_size):
            var val = scaled[v]
            if len(top_vals) < top_k:
                top_vals.append(val)
            else:
                var min_idx = 0
                for j in range(1, top_k):
                    if top_vals[j] < top_vals[min_idx]:
                        min_idx = j
                if val > top_vals[min_idx]:
                    top_vals[min_idx] = val
        cutoff = top_vals[0]
        for j in range(1, len(top_vals)):
            if top_vals[j] < cutoff:
                cutoff = top_vals[j]

    var max_v = Float32(-1e30)
    for v in range(vocab_size):
        if scaled[v] >= cutoff and scaled[v] > max_v:
            max_v = scaled[v]

    var probs = List[Float32](capacity=vocab_size)
    var s_exp = Float32(0.0)
    for v in range(vocab_size):
        if scaled[v] >= cutoff:
            var e = exp(scaled[v] - max_v)
            probs.append(e)
            s_exp += e
        else:
            probs.append(0.0)

    var target = _lcg_u01(rng) * s_exp
    var cdf = Float32(0.0)
    for v in range(vocab_size):
        cdf += probs[v]
        if cdf >= target:
            return Int32(v)
    return Int32(vocab_size - 1)


def generate_tokens(
    ctx: DeviceContext,
    mut gpt: GPT,
    prompt: List[Int32],
    max_new_tokens: Int,
    temperature: Float32,
    top_k: Int,
    seed: UInt64,
) raises -> List[Int32]:
    """Generate `max_new_tokens` autoregressively from `prompt`."""
    var seq = prompt.copy()
    if len(seq) == 0:
        seq.append(Int32(0))
    var rng = seed
    var V = gpt.config.vocab_size
    var block_size = min(gpt.config.block_size, gpt.max_seq_len)

    for _ in range(max_new_tokens):
        var start = 0
        if len(seq) > block_size:
            start = len(seq) - block_size
        var window = List[Int32]()
        for i in range(start, len(seq)):
            window.append(seq[i])

        var _ = gpt.forward(ctx, window, List[Int32](), False, 0)
        var last_row_offset = (len(window) - 1) * V
        var last_row = gpt.logits.slice_to_host(ctx, last_row_offset, V)
        var next_tok = _sample_next_token(
            last_row, 0, V, temperature, top_k, rng
        )
        seq.append(next_tok)
    return seq^


def generate_tokens_kv(
    ctx: DeviceContext,
    mut gpt: GPT,
    prompt: List[Int32],
    max_new_tokens: Int,
    temperature: Float32,
    top_k: Int,
    seed: UInt64,
) raises -> List[Int32]:
    """Generate `max_new_tokens` autoregressively using O(T) KV caching."""
    var seq = prompt.copy()
    if len(seq) == 0:
        seq.append(Int32(0))
    var rng = seed
    var V = gpt.config.vocab_size
    var block_size = gpt.config.block_size
    var cache = KVCache.create(ctx, gpt.config)

    # Prefill prompt tokens into KV cache
    var last_logits = List[Float32]()
    var start = 0
    if len(seq) > block_size:
        start = len(seq) - block_size
    var pos = 0
    for i in range(start, len(seq)):
        last_logits = gpt.forward_kv_step(ctx, seq[i], pos, cache)
        pos += 1

    for _ in range(max_new_tokens):
        var next_tok = _sample_next_token(last_logits, 0, V, temperature, top_k, rng)
        seq.append(next_tok)
        if pos >= block_size:
            # Reset cache on context overflow using sliding window
            cache.reset()
            var w_start = len(seq) - block_size + 1
            pos = 0
            for j in range(w_start, len(seq)):
                last_logits = gpt.forward_kv_step(ctx, seq[j], pos, cache)
                pos += 1
        else:
            last_logits = gpt.forward_kv_step(ctx, next_tok, pos, cache)
            pos += 1
    return seq^


def main() raises:
    var ckpt_path = String("ckpt_shakespeare.ckpt")
    var meta_path = String("")
    var prompt_text = String("\n")
    var tokens_str = String("")
    var max_new_tokens = 100
    var temperature = Float32(0.8)
    var top_k = 40
    var seed = UInt64(1337)

    var args = argv()
    var i = 1
    while i + 1 < len(args):
        var flag = String(args[i])
        var val = String(args[i + 1])
        if flag == "--ckpt":
            ckpt_path = val
        elif flag == "--meta":
            meta_path = val
        elif flag == "--prompt":
            prompt_text = val
        elif flag == "--tokens":
            tokens_str = val
        elif flag == "--max-new-tokens":
            max_new_tokens = atol(val)
        elif flag == "--temperature":
            temperature = Float32(atof(val))
        elif flag == "--top-k":
            top_k = atol(val)
        elif flag == "--seed":
            seed = UInt64(atol(val))
        i += 2

    var ctx = DeviceContext()
    var loaded = load_checkpoint(ctx, ckpt_path, batch_size=1, seq_len=0)

    var prompt_ids = List[Int32]()
    if meta_path != "":
        var tok = CharTokenizer.load(meta_path)
        prompt_ids = tok.encode(prompt_text)
        var out_ids = generate_tokens(
            ctx, loaded[0], prompt_ids, max_new_tokens, temperature, top_k, seed
        )
        print(tok.decode(out_ids))
    else:
        if tokens_str != "":
            for part in tokens_str.split(" "):
                var s = String(part)
                if s.byte_length() > 0:
                    prompt_ids.append(Int32(atol(s)))
        var out_ids = generate_tokens(
            ctx, loaded[0], prompt_ids, max_new_tokens, temperature, top_k, seed
        )
        var out_line = String("")
        for k in range(len(out_ids)):
            if k > 0:
                out_line += " "
            out_line += String(out_ids[k])
        print(out_line)
