"""Elementwise, bias, GELU, and Philox-2x32 dropout Metal GPU kernels."""

from std.math import ceildiv, tanh
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from nanogpt.tensor import GpuTensor

comptime BLOCK = 256


def _add_into_kernel(
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        out_ptr[unsafe_offset=idx] = a[unsafe_offset=idx] + b[unsafe_offset=idx]


def _add_inplace_kernel(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        a[unsafe_offset=idx] = a[unsafe_offset=idx] + b[unsafe_offset=idx]


def _add_bias_fwd_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    bias: Pointer[Float32, ImmutAnyOrigin],
    total: Int32,
    cols: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(total):
        var c = idx % Int(cols)
        out_ptr[unsafe_offset=idx] = out_ptr[unsafe_offset=idx] + bias[unsafe_offset=c]


def _add_bias_bwd_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    dbias: Pointer[Float32, MutAnyOrigin],
    rows: Int32,
    cols: Int32,
):
    """One thread per column `c`, summing `dout[r, c]` over all `r` in `0..rows`."""
    var c = Int(block_idx.x * block_dim.x + thread_idx.x)
    var c_i = Int(cols)
    var r_i = Int(rows)
    if c < c_i:
        var acc: Float32 = 0.0
        for r in range(r_i):
            acc += dout[unsafe_offset = r * c_i + c]
        dbias[unsafe_offset=c] = dbias[unsafe_offset=c] + acc


def _gelu_fwd_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    """GPT-2 tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))."""
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        var xv = x[unsafe_offset=idx]
        comptime k: Float32 = 0.7978845608028654  # sqrt(2 / pi)
        var inner = k * (xv + Float32(0.044715) * xv * xv * xv)
        out_ptr[unsafe_offset=idx] = Float32(0.5) * xv * (Float32(1.0) + tanh(inner))


def _gelu_bwd_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    dout: Pointer[Float32, ImmutAnyOrigin],
    dx: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    """Derivative of tanh-approximated GELU."""
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        var xv = x[unsafe_offset=idx]
        comptime k: Float32 = 0.7978845608028654
        var x2 = xv * xv
        var inner = k * (xv + Float32(0.044715) * xv * x2)
        var t = tanh(inner)
        var sech2 = Float32(1.0) - t * t
        var d_inner = k * (Float32(1.0) + Float32(0.134145) * x2)
        var dy_dx = Float32(0.5) * (Float32(1.0) + t) + Float32(0.5) * xv * sech2 * d_inner
        dx[unsafe_offset=idx] = dout[unsafe_offset=idx] * dy_dx


def _philox2x32_10(ctr0: UInt32, ctr1: UInt32, key: UInt32) -> UInt32:
    """10-round Philox-2x32 counter-based PRNG returning a uniform 32-bit integer."""
    comptime PHILOX_M0: UInt64 = 0xD256D193
    comptime PHILOX_W0: UInt32 = 0x9E3779B9
    var c0 = ctr0
    var c1 = ctr1
    var k = key
    for _ in range(10):
        var prod = UInt64(c0) * PHILOX_M0
        var hi = UInt32(prod >> 32)
        var lo = UInt32(prod & 0xFFFFFFFF)
        c0 = hi ^ k ^ c1
        c1 = lo
        k = k + PHILOX_W0
    return c0


def _dropout_fwd_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    mask: Pointer[Float32, MutAnyOrigin],
    n: Int32,
    p: Float32,
    scale: Float32,
    seed: UInt64,
):
    """Inverted dropout forward: keeps elements with prob (1 - p), scaled by 1/(1 - p)."""
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        var key = UInt32(seed & 0xFFFFFFFF)
        var ctr1 = UInt32(seed >> 32)
        var r_bits = _philox2x32_10(UInt32(idx), ctr1, key)
        # Map 32-bit unsigned int to [0, 1)
        var u = Float32(r_bits) * Float32(2.3283064365386963e-10)
        if u >= p:
            mask[unsafe_offset=idx] = 1.0
            out_ptr[unsafe_offset=idx] = x[unsafe_offset=idx] * scale
        else:
            mask[unsafe_offset=idx] = 0.0
            out_ptr[unsafe_offset=idx] = 0.0


def _dropout_bwd_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    mask: Pointer[Float32, ImmutAnyOrigin],
    dx: Pointer[Float32, MutAnyOrigin],
    n: Int32,
    scale: Float32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        dx[unsafe_offset=idx] = dout[unsafe_offset=idx] * mask[unsafe_offset=idx] * scale


def _identity_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        out_ptr[unsafe_offset=idx] = x[unsafe_offset=idx]


def add_into(
    ctx: DeviceContext, a: GpuTensor, b: GpuTensor, mut out: GpuTensor
) raises:
    """Compute `out = a + b` elementwise on the GPU."""
    var n = a.numel()
    ctx.enqueue_function[_add_into_kernel](
        a.device_buffer,
        b.device_buffer,
        out.device_buffer,
        Int32(n),
        grid_dim=ceildiv(n, BLOCK),
        block_dim=BLOCK,
    )


def add_inplace(ctx: DeviceContext, mut a: GpuTensor, b: GpuTensor) raises:
    """Compute `a += b` elementwise on the GPU."""
    var n = a.numel()
    ctx.enqueue_function[_add_inplace_kernel](
        a.device_buffer,
        b.device_buffer,
        Int32(n),
        grid_dim=ceildiv(n, BLOCK),
        block_dim=BLOCK,
    )


def add_bias_fwd(
    ctx: DeviceContext, mut out: GpuTensor, bias: GpuTensor, rows: Int, cols: Int
) raises:
    """Add 1D `bias[cols]` to each row of `out[rows, cols]` in-place."""
    var total = rows * cols
    ctx.enqueue_function[_add_bias_fwd_kernel](
        out.device_buffer,
        bias.device_buffer,
        Int32(total),
        Int32(cols),
        grid_dim=ceildiv(total, BLOCK),
        block_dim=BLOCK,
    )


def add_bias_bwd(
    ctx: DeviceContext, dout: GpuTensor, mut dbias: GpuTensor, rows: Int, cols: Int
) raises:
    """Accumulate `dbias[c] += sum_r dout[r, c]` on the GPU."""
    ctx.enqueue_function[_add_bias_bwd_kernel](
        dout.device_buffer,
        dbias.device_buffer,
        Int32(rows),
        Int32(cols),
        grid_dim=ceildiv(cols, BLOCK),
        block_dim=BLOCK,
    )


def gelu_fwd(ctx: DeviceContext, x: GpuTensor, mut out: GpuTensor) raises:
    """Compute GPT-2 tanh-approximated GELU forward pass."""
    var n = x.numel()
    ctx.enqueue_function[_gelu_fwd_kernel](
        x.device_buffer,
        out.device_buffer,
        Int32(n),
        grid_dim=ceildiv(n, BLOCK),
        block_dim=BLOCK,
    )


def gelu_bwd(
    ctx: DeviceContext, x: GpuTensor, dout: GpuTensor, mut dx: GpuTensor
) raises:
    """Compute GPT-2 tanh-approximated GELU backward pass."""
    var n = x.numel()
    ctx.enqueue_function[_gelu_bwd_kernel](
        x.device_buffer,
        dout.device_buffer,
        dx.device_buffer,
        Int32(n),
        grid_dim=ceildiv(n, BLOCK),
        block_dim=BLOCK,
    )


def dropout_fwd(
    ctx: DeviceContext,
    x: GpuTensor,
    mut out: GpuTensor,
    mut mask: GpuTensor,
    p: Float32,
    seed: UInt64,
    train: Bool,
) raises:
    """Inverted dropout forward pass. Identity when `not train` or `p <= 0.0`."""
    var n = x.numel()
    if not train or p <= 0.0:
        ctx.enqueue_function[_identity_kernel](
            x.device_buffer,
            out.device_buffer,
            Int32(n),
            grid_dim=ceildiv(n, BLOCK),
            block_dim=BLOCK,
        )
        return
    if p >= 1.0:
        out.zero_(ctx)
        mask.zero_(ctx)
        return
    var scale = Float32(1.0) / (Float32(1.0) - p)
    ctx.enqueue_function[_dropout_fwd_kernel](
        x.device_buffer,
        out.device_buffer,
        mask.device_buffer,
        Int32(n),
        p,
        scale,
        seed,
        grid_dim=ceildiv(n, BLOCK),
        block_dim=BLOCK,
    )


def dropout_bwd(
    ctx: DeviceContext,
    dout: GpuTensor,
    mask: GpuTensor,
    mut dx: GpuTensor,
    p: Float32,
) raises:
    """Inverted dropout backward pass using saved `mask`."""
    var n = dout.numel()
    if p <= 0.0:
        ctx.enqueue_function[_identity_kernel](
            dout.device_buffer,
            dx.device_buffer,
            Int32(n),
            grid_dim=ceildiv(n, BLOCK),
            block_dim=BLOCK,
        )
        return
    if p >= 1.0:
        dx.zero_(ctx)
        return
    var scale = Float32(1.0) / (Float32(1.0) - p)
    ctx.enqueue_function[_dropout_bwd_kernel](
        dout.device_buffer,
        mask.device_buffer,
        dx.device_buffer,
        Int32(n),
        scale,
        grid_dim=ceildiv(n, BLOCK),
        block_dim=BLOCK,
    )
