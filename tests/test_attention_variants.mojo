from std.math import exp
from max.gpu.host import DeviceContext
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.attention_variants import gqa_fwd, gqa_bwd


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


def main() raises:
    var ctx = DeviceContext()
    test_gqa(ctx)
    print("test_attention_variants PASSED!")
