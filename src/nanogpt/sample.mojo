"""Autoregressive text/token sampling CLI for nanoGPT on Apple Silicon Metal."""

from std.math import exp
from max.gpu.host import DeviceContext
from nanogpt.data import CharTokenizer
from nanogpt.model import GPT, KVCache
from nanogpt.checkpoint import load_checkpoint
from nanogpt.cli_args import (
    argv_to_list,
    has_help_flag,
    next_flag_value,
    parse_bool_flag,
    load_char_tokenizer,
)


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


def print_sample_help():
    print(
        "Usage: sample [OPTIONS]\n\n"
        "Autoregressive GPT text/token generation options:\n"
        "  --ckpt PATH            Checkpoint path                 (default: ckpt_shakespeare.ckpt)\n"
        "  --meta PATH            CharTokenizer meta.json (decodes UTF-8 output)\n"
        "  --prompt TEXT          Text prompt when --meta is set  (default: \\n)\n"
        "  --tokens 'ID ...'      Space-separated token IDs when --meta is unset\n"
        "  --max-new-tokens N     Number of generated tokens      (default: 100)\n"
        "  --temperature F        Sampling temperature (0=greedy) (default: 0.8)\n"
        "  --top-k N              Top-k cutoff (0=disabled)       (default: 40)\n"
        "  --kv-cache BOOL        Use O(T) KV cache decoding      (default: true)\n"
        "  --seed N               PRNG seed                       (default: 1337)\n"
        "  -h, --help             Show this help message"
    )


def parse_token_ids(tokens_str: String) raises -> List[Int32]:
    """Parse space-separated integer token IDs into `List[Int32]`."""
    var ids = List[Int32]()
    if tokens_str != "":
        for part in tokens_str.split(" "):
            var s = String(part)
            if s.byte_length() > 0:
                ids.append(Int32(atol(s)))
    return ids^


def format_token_ids(ids: List[Int32]) -> String:
    """Format `List[Int32]` as space-separated string."""
    var out_line = String("")
    for k in range(len(ids)):
        if k > 0:
            out_line += " "
        out_line += String(ids[k])
    return out_line


def run_sample(args: List[String]) raises:
    if has_help_flag(args):
        print_sample_help()
        return

    var ckpt_path = String("ckpt_shakespeare.ckpt")
    var meta_path = String("")
    var prompt_text = String("\n")
    var tokens_str = String("")
    var max_new_tokens = 100
    var temperature = Float32(0.8)
    var top_k = 40
    var use_kv_cache = True
    var seed = UInt64(1337)

    var i = 0
    while i < len(args):
        var kv = next_flag_value(args, i, "sample")
        var flag = kv[0]
        var val = kv[1]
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
        elif flag == "--kv-cache":
            use_kv_cache = parse_bool_flag(val, "--kv-cache")
        elif flag == "--seed":
            seed = UInt64(atol(val))
        else:
            raise Error("sample: unknown flag '" + flag + "' (use --help)")

    if max_new_tokens < 0 or top_k < 0 or temperature < 0.0:
        raise Error("sample: --max-new-tokens, --top-k, and --temperature must be >= 0")

    var ctx = DeviceContext()
    var loaded = load_checkpoint(ctx, ckpt_path, batch_size=1, seq_len=0)

    var prompt_ids: List[Int32]
    if meta_path != "":
        var tok = CharTokenizer.load(meta_path)
        prompt_ids = tok.encode(prompt_text)
        var out_ids = generate_tokens_kv(
            ctx, loaded[0], prompt_ids, max_new_tokens, temperature, top_k, seed
        ) if use_kv_cache else generate_tokens(
            ctx, loaded[0], prompt_ids, max_new_tokens, temperature, top_k, seed
        )
        print(tok.decode(out_ids))
    else:
        prompt_ids = parse_token_ids(tokens_str)
        var out_ids = generate_tokens_kv(
            ctx, loaded[0], prompt_ids, max_new_tokens, temperature, top_k, seed
        ) if use_kv_cache else generate_tokens(
            ctx, loaded[0], prompt_ids, max_new_tokens, temperature, top_k, seed
        )
        print(format_token_ids(out_ids))


def main() raises:
    run_sample(argv_to_list())
