from std.math import cos, sin
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.rope import rope_fwd, rope_bwd
from nanogpt.model import GPT, KVCache
from nanogpt.sample import generate_tokens_kv
from nanogpt.speculative import speculative_generate


def test_rope_parity(ctx: DeviceContext) raises:
    comptime B = 2
    comptime H = 2
    comptime T = 4
    comptime HS = 6
    var theta = Float32(10000.0)
    var pos_offset = 3
    var total = B * H * T * HS

    var x_h = List[Float32]()
    var dy_h = List[Float32]()
    for i in range(total):
        x_h.append(Float32((i % 11) - 5) * 0.2)
        dy_h.append(Float32((i % 7) - 3) * 0.15)

    var x_d = GpuTensor.from_host(ctx, x_h, B * H, T, HS)
    var dy_d = GpuTensor.from_host(ctx, dy_h, B * H, T, HS)

    rope_fwd(ctx, x_d, B, H, T, HS, pos_offset, theta)
    var gpu_y = x_d.to_host(ctx)

    rope_bwd(ctx, dy_d, B, H, T, HS, pos_offset, theta)
    var gpu_dx = dy_d.to_host(ctx)

    var half = HS // 2
    for bh in range(B * H):
        for t in range(T):
            var pos = Float32(t + pos_offset)
            for i in range(half):
                var freq = Float32(1.0) / (theta ** (Float32(2 * i) / Float32(HS)))
                var ang = pos * freq
                var c = cos(ang)
                var s = sin(ang)
                var base = (bh * T + t) * HS + 2 * i
                var x0 = x_h[base]
                var x1 = x_h[base + 1]
                var exp_y0 = x0 * c - x1 * s
                var exp_y1 = x0 * s + x1 * c
                if abs(gpu_y[base] - exp_y0) >= 1e-4 or abs(gpu_y[base + 1] - exp_y1) >= 1e-4:
                    raise Error("rope_fwd mismatch")

                var dy0 = dy_h[base]
                var dy1 = dy_h[base + 1]
                var exp_dx0 = dy0 * c + dy1 * s
                var exp_dx1 = -dy0 * s + dy1 * c
                if abs(gpu_dx[base] - exp_dx0) >= 1e-4 or abs(gpu_dx[base + 1] - exp_dx1) >= 1e-4:
                    raise Error("rope_bwd mismatch")


def test_gpt_rope_finite_diff(ctx: DeviceContext) raises:
    var cfg = GPTConfig(
        block_size=8,
        vocab_size=11,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
        use_rope=True,
        rope_theta=10000.0,
    )
    var B = 2
    var T = 4
    var gpt = GPT.create(ctx, cfg, B, T)
    gpt.init_weights(ctx, 1337)

    var idx = List[Int32]()
    var targets = List[Int32]()
    for i in range(B * T):
        idx.append(Int32(i % 11))
        targets.append(Int32((i + 3) % 11))

    gpt.zero_grad(ctx)
    var _ = gpt.forward(ctx, idx, targets, False, 0)
    gpt.backward(ctx)

    # Verify wpe receives zero gradient when use_rope=True
    var dwpe = gpt.grads.wpe.to_host(ctx)
    for i in range(len(dwpe)):
        if dwpe[i] != 0.0:
            raise Error("Expected zero dwpe when use_rope=True")

    # Finite-diff check on c_attn_w[5]
    var dc_attn = gpt.grads.blocks[0].c_attn_w.to_host(ctx)
    var orig = gpt.params.blocks[0].c_attn_w.to_host(ctx)
    var eps = Float32(1e-3)
    var plus = orig.copy(); plus[5] = orig[5] + eps
    var minus = orig.copy(); minus[5] = orig[5] - eps

    var t_p = GpuTensor.from_host(ctx, plus, gpt.params.blocks[0].c_attn_w.d0, gpt.params.blocks[0].c_attn_w.d1)
    ctx.enqueue_copy(gpt.params.blocks[0].c_attn_w.device_buffer, t_p.device_buffer); ctx.synchronize()
    var l_plus = gpt.forward(ctx, idx, targets, False, 0)

    var t_m = GpuTensor.from_host(ctx, minus, gpt.params.blocks[0].c_attn_w.d0, gpt.params.blocks[0].c_attn_w.d1)
    ctx.enqueue_copy(gpt.params.blocks[0].c_attn_w.device_buffer, t_m.device_buffer); ctx.synchronize()
    var l_minus = gpt.forward(ctx, idx, targets, False, 0)

    var t_o = GpuTensor.from_host(ctx, orig, gpt.params.blocks[0].c_attn_w.d0, gpt.params.blocks[0].c_attn_w.d1)
    ctx.enqueue_copy(gpt.params.blocks[0].c_attn_w.device_buffer, t_o.device_buffer); ctx.synchronize()

    var num_grad = (l_plus - l_minus) / (Float32(2.0) * eps)
    if abs(num_grad - dc_attn[5]) >= 2e-2:
        raise Error("GPT RoPE finite-diff mismatch")


def _check_kv_parity_for_cfg(ctx: DeviceContext, use_rope: Bool) raises:
    var cfg = GPTConfig(
        block_size=8,
        vocab_size=11,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
        use_rope=use_rope,
    )
    var prompt = List[Int32]()
    prompt.append(2); prompt.append(5); prompt.append(1); prompt.append(7)

    # 1. Reference full-sequence forward
    var gpt_full = GPT.create(ctx, cfg, batch_size=1, seq_len=8)
    gpt_full.init_weights(ctx, 42)
    var _ = gpt_full.forward(ctx, prompt, List[Int32](), False, 0)
    var ref_logits = gpt_full.logits.slice_to_host(ctx, 3 * cfg.vocab_size, cfg.vocab_size)

    # 2. Incremental KV-cache forward (1 token at a time)
    var gpt_kv = GPT.create(ctx, cfg, batch_size=1, seq_len=8)
    gpt_kv.init_weights(ctx, 42)
    var cache = KVCache.create(ctx, cfg)
    var kv_logits = List[Float32]()
    for pos in range(4):
        kv_logits = gpt_kv.forward_kv_step(ctx, prompt[pos], pos, cache)

    for v in range(cfg.vocab_size):
        if abs(kv_logits[v] - ref_logits[v]) >= 1e-4:
            raise Error(
                "KV cache logits mismatch (use_rope="
                + String(use_rope)
                + ") at v="
                + String(v)
                + " kv="
                + String(kv_logits[v])
                + " ref="
                + String(ref_logits[v])
            )


def test_kv_cache_parity(ctx: DeviceContext) raises:
    _check_kv_parity_for_cfg(ctx, False)
    _check_kv_parity_for_cfg(ctx, True)


def test_speculative_decoding_greedy_parity(ctx: DeviceContext) raises:
    var target_cfg = GPTConfig(
        block_size=32,
        vocab_size=11,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
        use_rope=True,
    )
    var draft_cfg = GPTConfig(
        block_size=32,
        vocab_size=11,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
        use_rope=True,
    )
    var target = GPT.create(ctx, target_cfg, batch_size=1, seq_len=32)
    target.init_weights(ctx, 101)
    var draft = GPT.create(ctx, draft_cfg, batch_size=1, seq_len=32)
    draft.init_weights(ctx, 202)

    var prompt = List[Int32]()
    prompt.append(1); prompt.append(3); prompt.append(5)

    var ref_seq = generate_tokens_kv(ctx, target, prompt, 12, 0.0, 0, 42)
    var spec_seq = speculative_generate(ctx, target, draft, prompt, 12, 4, 0.0, 0, 42)

    if len(spec_seq) != len(ref_seq):
        raise Error("Speculative length mismatch")
    for i in range(len(ref_seq)):
        if spec_seq[i] != ref_seq[i]:
            raise Error(
                "Speculative greedy mismatch at pos "
                + String(i)
                + ": spec="
                + String(spec_seq[i])
                + " ref="
                + String(ref_seq[i])
            )


def main() raises:
    var ctx = DeviceContext()
    test_rope_parity(ctx)
    test_gpt_rope_finite_diff(ctx)
    test_kv_cache_parity(ctx)
    test_speculative_decoding_greedy_parity(ctx)
    print("test_rope_kv_spec PASSED!")
