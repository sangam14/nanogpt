from std.math import exp
from max.gpu.host import DeviceContext
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.attention_variants import (
    gqa_fwd,
    gqa_bwd,
    cross_attention_fwd,
    cross_attention_bwd,
    sparse_attention_fwd,
    sparse_attention_bwd,
    linear_attention_fwd,
    linear_attention_bwd,
    mla_fwd,
    mla_bwd,
)


def _assert_close(gpu: List[Float32], cpu: List[Float32], label: String, tol: Float32 = 1e-4) raises:
    if len(gpu) != len(cpu):
        raise Error(label + ": length mismatch")
    for i in range(len(gpu)):
        var diff = abs(gpu[i] - cpu[i])
        if diff >= tol:
            raise Error(
                label
                + ": mismatch at "
                + String(i)
                + " gpu="
                + String(gpu[i])
                + " cpu="
                + String(cpu[i])
            )


def test_gqa(ctx: DeviceContext) raises:
    comptime B = 2
    comptime H = 4
    comptime HKV = 2
    comptime T = 6
    comptime HS = 8
    var scale = Float32(1.0) / Float32(2.828427)

    var q_h = List[Float32]()
    var k_h = List[Float32]()
    var v_h = List[Float32]()
    var dout_h = List[Float32]()
    for i in range(B * H * T * HS):
        q_h.append(Float32((i % 13) - 6) * 0.15)
        dout_h.append(Float32((i % 7) - 3) * 0.2)
    for i in range(B * HKV * T * HS):
        k_h.append(Float32((i % 11) - 5) * 0.15)
        v_h.append(Float32((i % 9) - 4) * 0.15)

    var q_d = GpuTensor.from_host(ctx, q_h, B * H, T, HS)
    var k_d = GpuTensor.from_host(ctx, k_h, B * HKV, T, HS)
    var v_d = GpuTensor.from_host(ctx, v_h, B * HKV, T, HS)
    var out_d = GpuTensor.zeros(ctx, B * H, T, HS)
    var probs_d = GpuTensor.zeros(ctx, B * H, T, T)

    var dout_d = GpuTensor.from_host(ctx, dout_h, B * H, T, HS)
    var dq_d = GpuTensor.zeros(ctx, B * H, T, HS)
    var dk_d = GpuTensor.zeros(ctx, B * HKV, T, HS)
    var dv_d = GpuTensor.zeros(ctx, B * HKV, T, HS)

    gqa_fwd(ctx, q_d, k_d, v_d, out_d, probs_d, B, H, HKV, T, HS, scale)
    gqa_bwd(ctx, dout_d, q_d, k_d, v_d, probs_d, dq_d, dk_d, dv_d, B, H, HKV, T, HS, scale)

    # CPU reference
    var group_size = H // HKV
    var cpu_out = List[Float32](capacity=B * H * T * HS)
    var cpu_probs = List[Float32](capacity=B * H * T * T)
    var cpu_dq = List[Float32](capacity=B * H * T * HS)
    var cpu_dk = List[Float32](capacity=B * HKV * T * HS)
    var cpu_dv = List[Float32](capacity=B * HKV * T * HS)
    for _ in range(B * H * T * HS):
        cpu_out.append(0.0); cpu_dq.append(0.0)
    for _ in range(B * H * T * T):
        cpu_probs.append(0.0)
    for _ in range(B * HKV * T * HS):
        cpu_dk.append(0.0); cpu_dv.append(0.0)

    for b in range(B):
        for h in range(H):
            var hkv = h // group_size
            var q_base = (b * H + h) * T * HS
            var kv_base = (b * HKV + hkv) * T * HS
            var p_base = (b * H + h) * T * T
            for r in range(T):
                var max_v = Float32(-1e30)
                for c in range(r + 1):
                    var dot = Float32(0.0)
                    for d in range(HS):
                        dot += q_h[q_base + r * HS + d] * k_h[kv_base + c * HS + d]
                    var sc = dot * scale
                    if sc > max_v:
                        max_v = sc
                var s_exp = Float32(0.0)
                for c in range(r + 1):
                    var dot = Float32(0.0)
                    for d in range(HS):
                        dot += q_h[q_base + r * HS + d] * k_h[kv_base + c * HS + d]
                    var e = exp(dot * scale - max_v)
                    cpu_probs[p_base + r * T + c] = e
                    s_exp += e
                for c in range(r + 1):
                    cpu_probs[p_base + r * T + c] /= s_exp
                    for d in range(HS):
                        cpu_out[q_base + r * HS + d] += cpu_probs[p_base + r * T + c] * v_h[kv_base + c * HS + d]

                # Backward
                var dot_dp = Float32(0.0)
                for c in range(r + 1):
                    var dp = Float32(0.0)
                    for d in range(HS):
                        dp += dout_h[q_base + r * HS + d] * v_h[kv_base + c * HS + d]
                        cpu_dv[kv_base + c * HS + d] += cpu_probs[p_base + r * T + c] * dout_h[q_base + r * HS + d]
                    dot_dp += cpu_probs[p_base + r * T + c] * dp
                for c in range(r + 1):
                    var dp = Float32(0.0)
                    for d in range(HS):
                        dp += dout_h[q_base + r * HS + d] * v_h[kv_base + c * HS + d]
                    var dsc = cpu_probs[p_base + r * T + c] * (dp - dot_dp) * scale
                    for d in range(HS):
                        cpu_dq[q_base + r * HS + d] += dsc * k_h[kv_base + c * HS + d]
                        cpu_dk[kv_base + c * HS + d] += dsc * q_h[q_base + r * HS + d]

    _assert_close(out_d.to_host(ctx), cpu_out, "gqa_fwd")
    _assert_close(dq_d.to_host(ctx), cpu_dq, "gqa_bwd_dq")
    _assert_close(dk_d.to_host(ctx), cpu_dk, "gqa_bwd_dk")
    _assert_close(dv_d.to_host(ctx), cpu_dv, "gqa_bwd_dv")


def test_cross_attention(ctx: DeviceContext) raises:
    comptime B = 2
    comptime H = 2
    comptime TQ = 3
    comptime TKV = 5
    comptime HS = 4
    var scale = Float32(0.5)

    var q_h = List[Float32]()
    var dout_h = List[Float32]()
    for i in range(B * H * TQ * HS):
        q_h.append(Float32((i % 9) - 4) * 0.2)
        dout_h.append(Float32((i % 5) - 2) * 0.2)
    var k_h = List[Float32]()
    var v_h = List[Float32]()
    for i in range(B * H * TKV * HS):
        k_h.append(Float32((i % 7) - 3) * 0.2)
        v_h.append(Float32((i % 11) - 5) * 0.15)

    var q_d = GpuTensor.from_host(ctx, q_h, B * H, TQ, HS)
    var k_d = GpuTensor.from_host(ctx, k_h, B * H, TKV, HS)
    var v_d = GpuTensor.from_host(ctx, v_h, B * H, TKV, HS)
    var out_d = GpuTensor.zeros(ctx, B * H, TQ, HS)
    var probs_d = GpuTensor.zeros(ctx, B * H, TQ, TKV)
    var dout_d = GpuTensor.from_host(ctx, dout_h, B * H, TQ, HS)
    var dq_d = GpuTensor.zeros(ctx, B * H, TQ, HS)
    var dk_d = GpuTensor.zeros(ctx, B * H, TKV, HS)
    var dv_d = GpuTensor.zeros(ctx, B * H, TKV, HS)

    cross_attention_fwd(ctx, q_d, k_d, v_d, out_d, probs_d, B, H, TQ, TKV, HS, scale)
    cross_attention_bwd(ctx, dout_d, q_d, k_d, v_d, probs_d, dq_d, dk_d, dv_d, B, H, TQ, TKV, HS, scale)

    var cpu_out = List[Float32](capacity=B * H * TQ * HS)
    var cpu_dq = List[Float32](capacity=B * H * TQ * HS)
    for _ in range(B * H * TQ * HS):
        cpu_out.append(0.0); cpu_dq.append(0.0)
    var cpu_dk = List[Float32](capacity=B * H * TKV * HS)
    var cpu_dv = List[Float32](capacity=B * H * TKV * HS)
    for _ in range(B * H * TKV * HS):
        cpu_dk.append(0.0); cpu_dv.append(0.0)

    for bh in range(B * H):
        var qb = bh * TQ * HS
        var kvb = bh * TKV * HS
        for r in range(TQ):
            var max_v = Float32(-1e30)
            for c in range(TKV):
                var dot = Float32(0.0)
                for d in range(HS):
                    dot += q_h[qb + r * HS + d] * k_h[kvb + c * HS + d]
                if dot * scale > max_v:
                    max_v = dot * scale
            var s_exp = Float32(0.0)
            var row_p = List[Float32](capacity=TKV)
            for c in range(TKV):
                var dot = Float32(0.0)
                for d in range(HS):
                    dot += q_h[qb + r * HS + d] * k_h[kvb + c * HS + d]
                var e = exp(dot * scale - max_v)
                row_p.append(e)
                s_exp += e
            var dot_dp = Float32(0.0)
            for c in range(TKV):
                row_p[c] /= s_exp
                var dp = Float32(0.0)
                for d in range(HS):
                    cpu_out[qb + r * HS + d] += row_p[c] * v_h[kvb + c * HS + d]
                    dp += dout_h[qb + r * HS + d] * v_h[kvb + c * HS + d]
                    cpu_dv[kvb + c * HS + d] += row_p[c] * dout_h[qb + r * HS + d]
                dot_dp += row_p[c] * dp
            for c in range(TKV):
                var dp = Float32(0.0)
                for d in range(HS):
                    dp += dout_h[qb + r * HS + d] * v_h[kvb + c * HS + d]
                var dsc = row_p[c] * (dp - dot_dp) * scale
                for d in range(HS):
                    cpu_dq[qb + r * HS + d] += dsc * k_h[kvb + c * HS + d]
                    cpu_dk[kvb + c * HS + d] += dsc * q_h[qb + r * HS + d]

    _assert_close(out_d.to_host(ctx), cpu_out, "cross_attn_fwd")
    _assert_close(dq_d.to_host(ctx), cpu_dq, "cross_attn_dq")
    _assert_close(dk_d.to_host(ctx), cpu_dk, "cross_attn_dk")
    _assert_close(dv_d.to_host(ctx), cpu_dv, "cross_attn_dv")


def test_sparse_attention(ctx: DeviceContext) raises:
    comptime B = 1
    comptime H = 2
    comptime T = 6
    var window = 2
    var stride = 3
    var scores_h = List[Float32]()
    var dprobs_h = List[Float32]()
    for i in range(B * H * T * T):
        scores_h.append(Float32(1.0))
        dprobs_h.append(Float32(i % 5) * 0.1)

    var scores_d = GpuTensor.from_host(ctx, scores_h, B, H, T, T)
    var probs_d = GpuTensor.zeros(ctx, B, H, T, T)
    var dprobs_d = GpuTensor.from_host(ctx, dprobs_h, B, H, T, T)
    var dscores_d = GpuTensor.zeros(ctx, B, H, T, T)

    sparse_attention_fwd(ctx, scores_d, probs_d, B, H, T, window, stride, 1.0)
    sparse_attention_bwd(ctx, dprobs_d, probs_d, dscores_d, B, H, T, window, stride, 1.0)

    var p = probs_d.to_host(ctx)
    # Row 5 (T=5): window=2 allows cols 4,5; stride=3 allows cols 0,3 -> col 1 and col 2 must be 0.0!
    if p[5 * T + 1] != 0.0 or p[5 * T + 2] != 0.0:
        raise Error("sparse_attention_fwd failed to mask non-window/non-stride positions")
    if abs(p[5 * T + 0] - 0.25) >= 1e-4 or abs(p[5 * T + 4] - 0.25) >= 1e-4:
        raise Error("sparse_attention_fwd uniform weights mismatch")


def test_linear_attention(ctx: DeviceContext) raises:
    comptime B = 1
    comptime H = 2
    comptime T = 4
    comptime HS = 4
    var q_h = List[Float32]()
    var k_h = List[Float32]()
    var v_h = List[Float32]()
    var dout_h = List[Float32]()
    for i in range(B * H * T * HS):
        q_h.append(Float32((i % 7) - 3) * 0.2)
        k_h.append(Float32((i % 5) - 2) * 0.2)
        v_h.append(Float32((i % 9) - 4) * 0.2)
        dout_h.append(Float32((i % 3) - 1) * 0.3)

    var q_d = GpuTensor.from_host(ctx, q_h, B * H, T, HS)
    var k_d = GpuTensor.from_host(ctx, k_h, B * H, T, HS)
    var v_d = GpuTensor.from_host(ctx, v_h, B * H, T, HS)
    var out_d = GpuTensor.zeros(ctx, B * H, T, HS)
    var dout_d = GpuTensor.from_host(ctx, dout_h, B * H, T, HS)
    var dq_d = GpuTensor.zeros(ctx, B * H, T, HS)
    var dk_d = GpuTensor.zeros(ctx, B * H, T, HS)
    var dv_d = GpuTensor.zeros(ctx, B * H, T, HS)

    linear_attention_fwd(ctx, q_d, k_d, v_d, out_d, B, H, T, HS)
    linear_attention_bwd(ctx, dout_d, q_d, k_d, v_d, dq_d, dk_d, dv_d, B, H, T, HS)

    # Finite-difference check on q[0]
    var eps = Float32(1e-3)
    var q_p = q_h.copy(); q_p[0] += eps
    var q_m = q_h.copy(); q_m[0] -= eps
    var qp_d = GpuTensor.from_host(ctx, q_p, B * H, T, HS)
    var qm_d = GpuTensor.from_host(ctx, q_m, B * H, T, HS)
    var op_d = GpuTensor.zeros(ctx, B * H, T, HS)
    var om_d = GpuTensor.zeros(ctx, B * H, T, HS)
    linear_attention_fwd(ctx, qp_d, k_d, v_d, op_d, B, H, T, HS)
    linear_attention_fwd(ctx, qm_d, k_d, v_d, om_d, B, H, T, HS)
    var op_h = op_d.to_host(ctx)
    var om_h = om_d.to_host(ctx)
    var num_dq0 = Float32(0.0)
    for i in range(len(op_h)):
        num_dq0 += dout_h[i] * (op_h[i] - om_h[i]) / (Float32(2.0) * eps)
    var dq_h = dq_d.to_host(ctx)
    if abs(num_dq0 - dq_h[0]) >= 1e-2:
        raise Error("linear_attention_bwd dq[0] finite-diff mismatch")


def test_mla(ctx: DeviceContext) raises:
    comptime B = 2
    comptime T = 4
    comptime C = 8
    comptime H = 2
    comptime DC = 4
    var scale = Float32(0.5)

    var x_h = List[Float32]()
    for i in range(B * T * C):
        x_h.append(Float32((i % 9) - 4) * 0.1)
    var w_q_h = List[Float32]()
    for i in range(C * C):
        w_q_h.append(Float32((i % 7) - 3) * 0.05)
    var w_dkv_h = List[Float32]()
    for i in range(DC * C):
        w_dkv_h.append(Float32((i % 5) - 2) * 0.05)
    var w_ukv_h = List[Float32]()
    for i in range(C * DC):
        w_ukv_h.append(Float32((i % 11) - 5) * 0.05)
    var dout_h = List[Float32]()
    for i in range(B * T * C):
        dout_h.append(Float32((i % 3) - 1) * 0.2)

    var x_d = GpuTensor.from_host(ctx, x_h, B * T, C)
    var w_q_d = GpuTensor.from_host(ctx, w_q_h, C, C)
    var w_dkv_d = GpuTensor.from_host(ctx, w_dkv_h, DC, C)
    var w_uk_d = GpuTensor.from_host(ctx, w_ukv_h, C, DC)
    var w_uv_d = GpuTensor.from_host(ctx, w_ukv_h, C, DC)
    var out_d = GpuTensor.zeros(ctx, B * T, C)
    var c_kv_d = GpuTensor.zeros(ctx, B * T, DC)
    var probs_d = GpuTensor.zeros(ctx, B * H, T, T)

    mla_fwd(ctx, x_d, w_q_d, w_dkv_d, w_uk_d, w_uv_d, out_d, c_kv_d, probs_d, B, H, T, C, DC, scale)
    var dout_d = GpuTensor.from_host(ctx, dout_h, B * T, C)
    var dx_d = GpuTensor.zeros(ctx, B * T, C)
    var dw_q_d = GpuTensor.zeros(ctx, C, C)
    var dw_dkv_d = GpuTensor.zeros(ctx, DC, C)
    var dw_uk_d = GpuTensor.zeros(ctx, C, DC)
    var dw_uv_d = GpuTensor.zeros(ctx, C, DC)
    mla_bwd(
        ctx, dout_d, x_d, w_q_d, w_dkv_d, w_uk_d, w_uv_d, c_kv_d, probs_d,
        dx_d, dw_q_d, dw_dkv_d, dw_uk_d, dw_uv_d, B, H, T, C, DC, scale,
    )

    # Finite-difference check on w_dkv[0]
    var eps = Float32(1e-3)
    var wp = w_dkv_h.copy(); wp[0] += eps
    var wm = w_dkv_h.copy(); wm[0] -= eps
    var wp_d = GpuTensor.from_host(ctx, wp, DC, C)
    var wm_d = GpuTensor.from_host(ctx, wm, DC, C)
    var op_d = GpuTensor.zeros(ctx, B * T, C)
    var om_d = GpuTensor.zeros(ctx, B * T, C)
    var c_tmp = GpuTensor.zeros(ctx, B * T, DC)
    var p_tmp = GpuTensor.zeros(ctx, B * H, T, T)
    mla_fwd(ctx, x_d, w_q_d, wp_d, w_uk_d, w_uv_d, op_d, c_tmp, p_tmp, B, H, T, C, DC, scale)
    mla_fwd(ctx, x_d, w_q_d, wm_d, w_uk_d, w_uv_d, om_d, c_tmp, p_tmp, B, H, T, C, DC, scale)
    var op_h = op_d.to_host(ctx)
    var om_h = om_d.to_host(ctx)
    var num_g = Float32(0.0)
    for i in range(len(op_h)):
        num_g += dout_h[i] * (op_h[i] - om_h[i]) / (Float32(2.0) * eps)
    var dw_dkv_h = dw_dkv_d.to_host(ctx)
    if abs(num_g - dw_dkv_h[0]) >= 1e-2:
        raise Error("mla_bwd dw_dkv[0] finite-diff mismatch")


def main() raises:
    var ctx = DeviceContext()
    test_gqa(ctx)
    test_cross_attention(ctx)
    test_sparse_attention(ctx)
    test_linear_attention(ctx)
    test_mla(ctx)
    print("test_attention_variants PASSED!")
