from std.math import tanh, sqrt
from max.gpu.host import DeviceContext
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.elementwise import (
    add_into,
    add_inplace,
    add_bias_fwd,
    add_bias_bwd,
    gelu_fwd,
    gelu_bwd,
    dropout_fwd,
    dropout_bwd,
)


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


def test_add_and_bias(ctx: DeviceContext) raises:
    var a_h = List[Float32]()
    var b_h = List[Float32]()
    for i in range(20):
        a_h.append(Float32(i) * 0.25)
        b_h.append(Float32(i) * -0.1 + 1.0)

    var a_d = GpuTensor.from_host(ctx, a_h, 4, 5)
    var b_d = GpuTensor.from_host(ctx, b_h, 4, 5)
    var out_d = GpuTensor.zeros(ctx, 4, 5)

    add_into(ctx, a_d, b_d, out_d)
    var cpu_sum = List[Float32]()
    for i in range(20):
        cpu_sum.append(a_h[i] + b_h[i])
    _assert_close(out_d.to_host(ctx), cpu_sum, "add_into")

    add_inplace(ctx, a_d, b_d)
    _assert_close(a_d.to_host(ctx), cpu_sum, "add_inplace")

    var bias_h = List[Float32]()
    for c in range(5):
        bias_h.append(Float32(c) * 0.5 - 1.0)
    var bias_d = GpuTensor.from_host(ctx, bias_h, 5)
    add_bias_fwd(ctx, out_d, bias_d, 4, 5)
    var cpu_biased = List[Float32]()
    for r in range(4):
        for c in range(5):
            cpu_biased.append(cpu_sum[r * 5 + c] + bias_h[c])
    _assert_close(out_d.to_host(ctx), cpu_biased, "add_bias_fwd")

    var dbias_d = GpuTensor.zeros(ctx, 5)
    add_bias_bwd(ctx, out_d, dbias_d, 4, 5)
    var cpu_dbias = List[Float32]()
    for c in range(5):
        var s: Float32 = 0.0
        for r in range(4):
            s += cpu_biased[r * 5 + c]
        cpu_dbias.append(s)
    _assert_close(dbias_d.to_host(ctx), cpu_dbias, "add_bias_bwd")


def test_gelu(ctx: DeviceContext) raises:
    comptime N = 16
    var x_h = List[Float32]()
    var dout_h = List[Float32]()
    for i in range(N):
        x_h.append(Float32(i - 8) * 0.3)
        dout_h.append(Float32(i % 5) * 0.2 + 0.1)

    var x_d = GpuTensor.from_host(ctx, x_h, N)
    var out_d = GpuTensor.zeros(ctx, N)
    var dout_d = GpuTensor.from_host(ctx, dout_h, N)
    var dx_d = GpuTensor.zeros(ctx, N)

    gelu_fwd(ctx, x_d, out_d)
    gelu_bwd(ctx, x_d, dout_d, dx_d)

    var k: Float32 = sqrt(Float32(2.0) / Float32(3.141592653589793))
    var cpu_out = List[Float32]()
    var cpu_dx = List[Float32]()
    for i in range(N):
        var x = x_h[i]
        var x3 = x * x * x
        var inner = k * (x + Float32(0.044715) * x3)
        var t = tanh(inner)
        var y = Float32(0.5) * x * (Float32(1.0) + t)
        cpu_out.append(y)

        var sech2 = Float32(1.0) - t * t
        var d_inner = k * (Float32(1.0) + Float32(3.0) * Float32(0.044715) * x * x)
        var dy_dx = Float32(0.5) * (Float32(1.0) + t) + Float32(0.5) * x * sech2 * d_inner
        cpu_dx.append(dout_h[i] * dy_dx)

    _assert_close(out_d.to_host(ctx), cpu_out, "gelu_fwd")
    _assert_close(dx_d.to_host(ctx), cpu_dx, "gelu_bwd")


def test_dropout(ctx: DeviceContext) raises:
    comptime N = 128
    var x_h = List[Float32]()
    var dout_h = List[Float32]()
    for i in range(N):
        x_h.append(Float32(i + 1))
        dout_h.append(Float32(1.0))

    var x_d = GpuTensor.from_host(ctx, x_h, N)
    var out_d = GpuTensor.zeros(ctx, N)
    var mask_d = GpuTensor.zeros(ctx, N)
    var dout_d = GpuTensor.from_host(ctx, dout_h, N)
    var dx_d = GpuTensor.zeros(ctx, N)

    # Eval mode: identity
    dropout_fwd(ctx, x_d, out_d, mask_d, 0.5, 42, False)
    _assert_close(out_d.to_host(ctx), x_h, "dropout_eval")

    # Train mode p=0.5: kept entries scaled by 2.0, dropped entries 0.0
    dropout_fwd(ctx, x_d, out_d, mask_d, 0.5, 42, True)
    var out_h = out_d.to_host(ctx)
    var mask_h = mask_d.to_host(ctx)
    var kept = 0
    for i in range(N):
        if mask_h[i] == 1.0:
            kept += 1
            if out_h[i] != x_h[i] * 2.0:
                raise Error("Expected scaled output at " + String(i))
        elif mask_h[i] == 0.0:
            if out_h[i] != 0.0:
                raise Error("Expected zero output at " + String(i))
        else:
            raise Error("Mask must be 0 or 1")
    if kept == 0 or kept == N:
        raise Error("Expected a mix of kept and dropped elements for p=0.5")

    # Backward applies exact same mask and 1/(1-p) scale
    dropout_bwd(ctx, dout_d, mask_d, dx_d, 0.5)
    var dx_h = dx_d.to_host(ctx)
    for i in range(N):
        var exp_dx = Float32(2.0) if mask_h[i] == 1.0 else Float32(0.0)
        if dx_h[i] != exp_dx:
            raise Error("dropout_bwd mismatch at " + String(i))


def main() raises:
    var ctx = DeviceContext()
    test_add_and_bias(ctx)
    test_gelu(ctx)
    test_dropout(ctx)
    print("test_kernels_elementwise PASSED!")
