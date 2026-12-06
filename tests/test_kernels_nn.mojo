from std.math import exp, log, sqrt
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.layernorm import layernorm_fwd, layernorm_bwd
from nanogpt.kernels.attention import causal_softmax_fwd, causal_softmax_bwd
from nanogpt.kernels.embedding import embedding_fwd, embedding_bwd
from nanogpt.kernels.loss import cross_entropy_fwd_bwd


def _assert_close(gpu: List[Float32], cpu: List[Float32], label: String, tol: Float32 = 1e-4) raises:
    if len(gpu) != len(cpu):
        raise Error(label + ": length mismatch")
    for i in range(len(gpu)):
        var diff = gpu[i] - cpu[i]
        if diff < 0.0:
            diff = -diff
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


def _to_int32_dev(ctx: DeviceContext, vals: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(vals)
    var h = ctx.enqueue_create_host_buffer[DType.int32](n)
    for i in range(n):
        h[i] = vals[i]
    var d = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    return d^


def test_layernorm(ctx: DeviceContext) raises:
    comptime R = 12
    comptime C = 37
    var x_h = List[Float32]()
    var dout_h = List[Float32]()
    for i in range(R * C):
        x_h.append(Float32((i % 17) - 8) * 0.2)
        dout_h.append(Float32((i % 11) - 5) * 0.15)
    var w_h = List[Float32]()
    var b_h = List[Float32]()
    for c in range(C):
        w_h.append(Float32(0.8) + Float32(c) * 0.01)
        b_h.append(Float32(c - 18) * 0.02)

    var x_d = GpuTensor.from_host(ctx, x_h, R, C)
    var w_d = GpuTensor.from_host(ctx, w_h, C)
    var b_d = GpuTensor.from_host(ctx, b_h, C)
    var out_d = GpuTensor.zeros(ctx, R, C)
    var mean_d = GpuTensor.zeros(ctx, R)
    var rstd_d = GpuTensor.zeros(ctx, R)
    var dout_d = GpuTensor.from_host(ctx, dout_h, R, C)
    var dx_d = GpuTensor.zeros(ctx, R, C)
    var dw_d = GpuTensor.zeros(ctx, C)
    var db_d = GpuTensor.zeros(ctx, C)

    layernorm_fwd(ctx, x_d, w_d, b_d, out_d, mean_d, rstd_d, R, C)
    layernorm_bwd(ctx, dout_d, x_d, w_d, mean_d, rstd_d, dx_d, dw_d, db_d, R, C)

    var cpu_out = List[Float32](capacity=R * C)
    var cpu_dx = List[Float32](capacity=R * C)
    var cpu_dw = List[Float32](capacity=C)
    var cpu_db = List[Float32](capacity=C)
    for _ in range(C):
        cpu_dw.append(0.0)
        cpu_db.append(0.0)

    var eps: Float32 = 1e-5
    for r in range(R):
        var m: Float32 = 0.0
        for c in range(C):
            m += x_h[r * C + c]
        m /= Float32(C)
        var v: Float32 = 0.0
        for c in range(C):
            var d = x_h[r * C + c] - m
            v += d * d
        v /= Float32(C)
        var rs = Float32(1.0) / sqrt(v + eps)

        var dnorm_mean: Float32 = 0.0
        var dnorm_norm_mean: Float32 = 0.0
        for c in range(C):
            var norm = (x_h[r * C + c] - m) * rs
            cpu_out.append(norm * w_h[c] + b_h[c])
            var dout_v = dout_h[r * C + c]
            cpu_db[c] += dout_v
            cpu_dw[c] += dout_v * norm
            var dnorm = dout_v * w_h[c]
            dnorm_mean += dnorm
            dnorm_norm_mean += dnorm * norm
        dnorm_mean /= Float32(C)
        dnorm_norm_mean /= Float32(C)
        for c in range(C):
            var norm = (x_h[r * C + c] - m) * rs
            var dnorm = dout_h[r * C + c] * w_h[c]
            cpu_dx.append((dnorm - dnorm_mean - norm * dnorm_norm_mean) * rs)

    _assert_close(out_d.to_host(ctx), cpu_out, "layernorm_fwd")
    _assert_close(dx_d.to_host(ctx), cpu_dx, "layernorm_bwd_dx")
    _assert_close(dw_d.to_host(ctx), cpu_dw, "layernorm_bwd_dw")
    _assert_close(db_d.to_host(ctx), cpu_db, "layernorm_bwd_db")


def test_causal_softmax(ctx: DeviceContext) raises:
    comptime B = 2
    comptime H = 3
    comptime T = 6
    var scale: Float32 = 0.25
    var total = B * H * T * T
    var scores_h = List[Float32]()
    var dprobs_h = List[Float32]()
    for i in range(total):
        scores_h.append(Float32((i % 13) - 6) * 0.3)
        dprobs_h.append(Float32((i % 7) - 3) * 0.2)

    var scores_d = GpuTensor.from_host(ctx, scores_h, B, H, T, T)
    var probs_d = GpuTensor.zeros(ctx, B, H, T, T)
    var dprobs_d = GpuTensor.from_host(ctx, dprobs_h, B, H, T, T)
    var dscores_d = GpuTensor.zeros(ctx, B, H, T, T)

    causal_softmax_fwd(ctx, scores_d, probs_d, B, H, T, scale)
    causal_softmax_bwd(ctx, dprobs_d, probs_d, dscores_d, B, H, T, scale)

    var gpu_probs = probs_d.to_host(ctx)
    var gpu_dscores = dscores_d.to_host(ctx)

    var cpu_probs = List[Float32](capacity=total)
    var cpu_dscores = List[Float32](capacity=total)
    for _ in range(total):
        cpu_probs.append(0.0)
        cpu_dscores.append(0.0)

    for bh in range(B * H):
        for r in range(T):
            var base = (bh * T + r) * T
            var max_v: Float32 = -1e30
            for c in range(r + 1):
                var v = scores_h[base + c] * scale
                if v > max_v:
                    max_v = v
            var s_exp: Float32 = 0.0
            for c in range(r + 1):
                var e = exp(scores_h[base + c] * scale - max_v)
                cpu_probs[base + c] = e
                s_exp += e
            var dot: Float32 = 0.0
            for c in range(r + 1):
                cpu_probs[base + c] /= s_exp
                dot += cpu_probs[base + c] * dprobs_h[base + c]
            for c in range(r + 1):
                cpu_dscores[base + c] = cpu_probs[base + c] * (dprobs_h[base + c] - dot) * scale
            # Verify upper triangle strictly 0.0
            for c in range(r + 1, T):
                if gpu_probs[base + c] != 0.0:
                    raise Error("Upper triangle prob not zero")
                if gpu_dscores[base + c] != 0.0:
                    raise Error("Upper triangle dscore not zero")

    _assert_close(gpu_probs, cpu_probs, "causal_softmax_fwd")
    _assert_close(gpu_dscores, cpu_dscores, "causal_softmax_bwd")


def test_embedding(ctx: DeviceContext) raises:
    comptime B = 2
    comptime T = 3
    comptime V = 8
    comptime C = 5
    # Repeated identical token IDs [5, 5, 5, 5, 2, 5] to test race-free dwte
    var idx_h = List[Int32]()
    idx_h.append(5)
    idx_h.append(5)
    idx_h.append(5)
    idx_h.append(5)
    idx_h.append(2)
    idx_h.append(5)
    var idx_dev = _to_int32_dev(ctx, idx_h)

    var wte_h = List[Float32]()
    for i in range(V * C):
        wte_h.append(Float32(i) * 0.1)
    var wpe_h = List[Float32]()
    for i in range(T * C):
        wpe_h.append(Float32(i) * -0.05)
    var dout_h = List[Float32]()
    for i in range(B * T * C):
        dout_h.append(Float32(i + 1) * 0.1)

    var wte_d = GpuTensor.from_host(ctx, wte_h, V, C)
    var wpe_d = GpuTensor.from_host(ctx, wpe_h, T, C)
    var out_d = GpuTensor.zeros(ctx, B, T, C)
    var dout_d = GpuTensor.from_host(ctx, dout_h, B, T, C)
    var dwte_d = GpuTensor.zeros(ctx, V, C)
    var dwpe_d = GpuTensor.zeros(ctx, T, C)

    embedding_fwd(ctx, idx_dev, wte_d, wpe_d, out_d, B, T, C)
    embedding_bwd(ctx, idx_dev, dout_d, dwte_d, dwpe_d, B, T, C)

    var cpu_out = List[Float32]()
    var cpu_dwte = List[Float32]()
    for _ in range(V * C):
        cpu_dwte.append(0.0)
    var cpu_dwpe = List[Float32]()
    for _ in range(T * C):
        cpu_dwpe.append(0.0)

    for b in range(B):
        for t in range(T):
            var tok = Int(idx_h[b * T + t])
            for c in range(C):
                cpu_out.append(wte_h[tok * C + c] + wpe_h[t * C + c])
                var g = dout_h[(b * T + t) * C + c]
                cpu_dwte[tok * C + c] += g
                cpu_dwpe[t * C + c] += g

    _assert_close(out_d.to_host(ctx), cpu_out, "embedding_fwd")
    _assert_close(dwte_d.to_host(ctx), cpu_dwte, "embedding_bwd_dwte")
    _assert_close(dwpe_d.to_host(ctx), cpu_dwpe, "embedding_bwd_dwpe")


def test_cross_entropy(ctx: DeviceContext) raises:
    comptime B = 2
    comptime T = 3
    comptime V = 7
    var logits_h = List[Float32]()
    for i in range(B * T * V):
        logits_h.append(Float32((i % 11) - 5) * 0.4)
    var targets_h = List[Int32]()
    targets_h.append(0)
    targets_h.append(3)
    targets_h.append(6)
    targets_h.append(1)
    targets_h.append(4)
    targets_h.append(2)

    var logits_d = GpuTensor.from_host(ctx, logits_h, B * T, V)
    var targets_dev = _to_int32_dev(ctx, targets_h)
    var probs_d = GpuTensor.zeros(ctx, B * T, V)
    var dlogits_d = GpuTensor.zeros(ctx, B * T, V)

    var gpu_loss = cross_entropy_fwd_bwd(ctx, logits_d, targets_dev, probs_d, dlogits_d, B, T, V)
    var gpu_dlogits = dlogits_d.to_host(ctx)

    var cpu_loss: Float32 = 0.0
    var cpu_dlogits = List[Float32](capacity=B * T * V)
    var inv_bt = Float32(1.0) / Float32(B * T)
    for row in range(B * T):
        var base = row * V
        var max_v: Float32 = -1e30
        for v in range(V):
            if logits_h[base + v] > max_v:
                max_v = logits_h[base + v]
        var s_exp: Float32 = 0.0
        for v in range(V):
            s_exp += exp(logits_h[base + v] - max_v)
        var tgt = Int(targets_h[row])
        var row_sum: Float32 = 0.0
        for v in range(V):
            var p = exp(logits_h[base + v] - max_v) / s_exp
            if v == tgt:
                cpu_loss -= log(p)
            var dl = (p - (Float32(1.0) if v == tgt else Float32(0.0))) * inv_bt
            cpu_dlogits.append(dl)
            row_sum += gpu_dlogits[base + v]
        if row_sum > 1e-5 or row_sum < -1e-5:
            raise Error("cross_entropy dlogits row did not sum to 0")
    cpu_loss *= inv_bt

    var ldiff = gpu_loss - cpu_loss
    if ldiff < 0.0:
        ldiff = -ldiff
    if ldiff >= 1e-4:
        raise Error("cross_entropy loss mismatch")
    _assert_close(gpu_dlogits, cpu_dlogits, "cross_entropy_dlogits")


def main() raises:
    var ctx = DeviceContext()
    test_layernorm(ctx)
    test_causal_softmax(ctx)
    test_embedding(ctx)
    test_cross_entropy(ctx)
    print("test_kernels_nn PASSED!")
