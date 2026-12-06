"""Speculative Decoding in pure Mojo (Leviathan et al. 2022, arXiv:2211.17192).

Uses a smaller `draft` GPT (with `KVCache`) to propose `gamma` candidate tokens,
then verifies all `gamma` tokens in a single batched `target.forward()` pass
using exact rejection sampling so the output distribution matches `target`.
"""

from std.math import exp
from max.gpu.host import DeviceContext
from nanogpt.model import GPT, KVCache
from nanogpt.sample import _lcg_u01, _sample_next_token


def _logits_to_probs(
    logits: List[Float32], offset: Int, V: Int, temperature: Float32, top_k: Int
) -> List[Float32]:
    """Convert a logit row to a normalized probability distribution."""
    var probs = List[Float32](capacity=V)
    if temperature <= 0.0:
        var best_i = 0
        var best_v = logits[offset]
        for v in range(1, V):
            if logits[offset + v] > best_v:
                best_v = logits[offset + v]
                best_i = v
        for v in range(V):
            probs.append(Float32(1.0) if v == best_i else Float32(0.0))
        return probs^

    var scaled = List[Float32](capacity=V)
    for v in range(V):
        scaled.append(logits[offset + v] / temperature)

    var cutoff = Float32(-1e30)
    if top_k > 0 and top_k < V:
        var top_vals = List[Float32](capacity=top_k)
        for v in range(V):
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
    for v in range(V):
        if scaled[v] >= cutoff and scaled[v] > max_v:
            max_v = scaled[v]

    var s_exp = Float32(0.0)
    for v in range(V):
        if scaled[v] >= cutoff:
            var e = exp(scaled[v] - max_v)
            probs.append(e)
            s_exp += e
        else:
            probs.append(0.0)
    var inv_s = Float32(1.0) / s_exp
    for v in range(V):
        probs[v] *= inv_s
    return probs^


def _sample_from_probs(probs: List[Float32], mut rng: UInt64) -> Int32:
    var target = _lcg_u01(rng)
    var cdf = Float32(0.0)
    var V = len(probs)
    for v in range(V):
        cdf += probs[v]
        if cdf >= target:
            return Int32(v)
    return Int32(V - 1)


def _sample_residual(
    p_target: List[Float32], p_draft: List[Float32], mut rng: UInt64
) -> Int32:
    """Sample from normalized `max(0, p_target - p_draft)`."""
    var V = len(p_target)
    var diff = List[Float32](capacity=V)
    var total = Float32(0.0)
    for v in range(V):
        var d = p_target[v] - p_draft[v]
        if d < 0.0:
            d = 0.0
        diff.append(d)
        total += d
    if total <= 1e-12:
        return _sample_from_probs(p_target, rng)
    var inv = Float32(1.0) / total
    for v in range(V):
        diff[v] *= inv
    return _sample_from_probs(diff, rng)


def speculative_generate(
    ctx: DeviceContext,
    mut target: GPT,
    mut draft: GPT,
    prompt: List[Int32],
    max_new_tokens: Int,
    gamma: Int = 4,
    temperature: Float32 = 0.8,
    top_k: Int = 40,
    seed: UInt64 = 1337,
) raises -> List[Int32]:
    """Generate `max_new_tokens` using `draft` proposals verified by `target`."""
    var seq = prompt.copy()
    if len(seq) == 0:
        seq.append(Int32(0))
    var start_len = len(seq)
    var rng = seed
    var V = target.config.vocab_size
    var block_size = min(target.config.block_size, draft.config.block_size)

    var draft_cache = KVCache.create(ctx, draft.config)

    while len(seq) - start_len < max_new_tokens:
        var remaining = max_new_tokens - (len(seq) - start_len)
        var k_steps = min(gamma, remaining)
        var w_start = 0
        if len(seq) + k_steps > block_size:
            w_start = len(seq) + k_steps - block_size
            if w_start > len(seq):
                w_start = len(seq) - 1

        # 1. Prefill draft KV cache over current window
        draft_cache.reset()
        var draft_logits = List[Float32]()
        var pos = 0
        for i in range(w_start, len(seq)):
            draft_logits = draft.forward_kv_step(ctx, seq[i], pos, draft_cache)
            pos += 1

        # 2. Roll out `k_steps` draft tokens
        var draft_toks = List[Int32](capacity=k_steps)
        var draft_probs_list = List[List[Float32]]()
        for step_j in range(k_steps):
            var q_probs = _logits_to_probs(draft_logits, 0, V, temperature, top_k)
            var tok = _sample_next_token(draft_logits, 0, V, temperature, top_k, rng)
            draft_toks.append(tok)
            draft_probs_list.append(q_probs^)
            if step_j + 1 < k_steps and pos < block_size:
                draft_logits = draft.forward_kv_step(ctx, tok, pos, draft_cache)
                pos += 1

        # 3. Single batched target verification over [window + draft_toks]
        var verify_seq = List[Int32]()
        for i in range(w_start, len(seq)):
            verify_seq.append(seq[i])
        var prefix_len = len(verify_seq)
        for j in range(len(draft_toks)):
            verify_seq.append(draft_toks[j])

        var _ = target.forward(ctx, verify_seq, List[Int32](), False, 0)
        var target_logits = target.logits.slice_to_host(
            ctx, (prefix_len - 1) * V, (len(draft_toks) + 1) * V
        )

        # 4. Exact rejection sampling
        var all_accepted = True
        for j in range(len(draft_toks)):
            var p_t = _logits_to_probs(target_logits, j * V, V, temperature, top_k)
            var tok = draft_toks[j]
            var pt_tok = p_t[Int(tok)]
            var pd_tok = draft_probs_list[j][Int(tok)]

            var accepted = False
            if temperature <= 0.0:
                accepted = pt_tok >= 0.5
            else:
                var accept_prob = pt_tok / pd_tok if pd_tok > 1e-12 else Float32(1.0)
                if accept_prob >= 1.0 or _lcg_u01(rng) < accept_prob:
                    accepted = True

            if accepted:
                seq.append(tok)
                if len(seq) - start_len >= max_new_tokens:
                    all_accepted = False
                    break
            else:
                var corr = (
                    _sample_from_probs(p_t, rng)
                    if temperature <= 0.0
                    else _sample_residual(p_t, draft_probs_list[j], rng)
                )
                seq.append(corr)
                all_accepted = False
                break

        # 5. Bonus token from target if all draft tokens were accepted
        if all_accepted and len(seq) - start_len < max_new_tokens:
            var p_bonus = _logits_to_probs(
                target_logits, len(draft_toks) * V, V, temperature, top_k
            )
            seq.append(_sample_from_probs(p_bonus, rng))

    return seq^
