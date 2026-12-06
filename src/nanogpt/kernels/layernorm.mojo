"""LayerNorm forward and backward Metal GPU kernels.

Forward (per row r in 0..rows):
  mean[r] = (1/C) * sum_c x[r, c]
  var[r]  = (1/C) * sum_c (x[r, c] - mean[r])^2
  rstd[r] = 1 / sqrt(var[r] + eps)
  out[r, c] = (x[r, c] - mean[r]) * rstd[r] * weight[c] + bias[c]

Backward:
  dnorm = dout * weight
  dx[r, c] = rstd[r] * (dnorm[r, c] - mean_c(dnorm) - norm[r, c] * mean_c(dnorm * norm))
  dweight[c] += sum_r dout[r, c] * norm[r, c]
  dbias[c]   += sum_r dout[r, c]
"""

from std.math import ceildiv, sqrt
from std.memory import stack_allocation
from max.gpu import block_idx, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.tensor import GpuTensor

comptime LN_BLOCK = 128


def _layernorm_fwd_kernel[
    has_bias: Bool
](
    x: Pointer[Float32, ImmutAnyOrigin],
    weight: Pointer[Float32, ImmutAnyOrigin],
    bias: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    mean: Pointer[Float32, MutAnyOrigin],
    rstd: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    eps: Float32,
):
    var sdata = stack_allocation[
        LN_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var r = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var c_i = Int(cols)
    var base = r * c_i

    # 1. Compute mean
    var local_sum: Float32 = 0.0
    var c = tid
    while c < c_i:
        local_sum += x[unsafe_offset = base + c]
        c += LN_BLOCK
    sdata[unsafe_offset=tid] = local_sum
    barrier()

    var stride = LN_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
            )
        barrier()
        stride //= 2
    var m = sdata[unsafe_offset=0] / Float32(c_i)
    if tid == 0:
        mean[unsafe_offset=r] = m
    barrier()

    # 2. Compute variance
    var local_var: Float32 = 0.0
    c = tid
    while c < c_i:
        var d = x[unsafe_offset = base + c] - m
        local_var += d * d
        c += LN_BLOCK
    sdata[unsafe_offset=tid] = local_var
    barrier()

    stride = LN_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
            )
        barrier()
        stride //= 2
    var rs = Float32(1.0) / sqrt(sdata[unsafe_offset=0] / Float32(c_i) + eps)
    if tid == 0:
        rstd[unsafe_offset=r] = rs
    barrier()

    # 3. Normalize and affine transform
    c = tid
    while c < c_i:
        var norm = (x[unsafe_offset = base + c] - m) * rs
        var val = norm * weight[unsafe_offset=c]
        comptime if has_bias:
            val += bias[unsafe_offset=c]
        out_ptr[unsafe_offset = base + c] = val
        c += LN_BLOCK


def _layernorm_bwd_dx_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    x: Pointer[Float32, ImmutAnyOrigin],
    weight: Pointer[Float32, ImmutAnyOrigin],
    mean: Pointer[Float32, ImmutAnyOrigin],
    rstd: Pointer[Float32, ImmutAnyOrigin],
    dx: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
):
    var s1 = stack_allocation[
        LN_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var s2 = stack_allocation[
        LN_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var r = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var c_i = Int(cols)
    var base = r * c_i
    var m = mean[unsafe_offset=r]
    var rs = rstd[unsafe_offset=r]

    var sum1: Float32 = 0.0
    var sum2: Float32 = 0.0
    var c = tid
    while c < c_i:
        var norm = (x[unsafe_offset = base + c] - m) * rs
        var dnorm = dout[unsafe_offset = base + c] * weight[unsafe_offset=c]
        sum1 += dnorm
        sum2 += dnorm * norm
        c += LN_BLOCK
    s1[unsafe_offset=tid] = sum1
    s2[unsafe_offset=tid] = sum2
    barrier()

    var stride = LN_BLOCK // 2
    while stride > 0:
        if tid < stride:
            s1[unsafe_offset=tid] = s1[unsafe_offset=tid] + s1[unsafe_offset = tid + stride]
            s2[unsafe_offset=tid] = s2[unsafe_offset=tid] + s2[unsafe_offset = tid + stride]
        barrier()
        stride //= 2

    var dnorm_mean = s1[unsafe_offset=0] / Float32(c_i)
    var dnorm_norm_mean = s2[unsafe_offset=0] / Float32(c_i)
    barrier()

    c = tid
    while c < c_i:
        var norm = (x[unsafe_offset = base + c] - m) * rs
        var dnorm = dout[unsafe_offset = base + c] * weight[unsafe_offset=c]
        dx[unsafe_offset = base + c] = (
            dnorm - dnorm_mean - norm * dnorm_norm_mean
        ) * rs
        c += LN_BLOCK


def _layernorm_bwd_dw_db_kernel[
    has_bias: Bool
](
    dout: Pointer[Float32, ImmutAnyOrigin],
    x: Pointer[Float32, ImmutAnyOrigin],
    mean: Pointer[Float32, ImmutAnyOrigin],
    rstd: Pointer[Float32, ImmutAnyOrigin],
    dweight: Pointer[Float32, MutAnyOrigin],
    dbias: Pointer[Float32, MutAnyOrigin],
    rows: Int32,
    cols: Int32,
):
    var c = Int(block_idx.x * LN_BLOCK + thread_idx.x)
    var r_i = Int(rows)
    var c_i = Int(cols)
    if c < c_i:
        var dw_acc: Float32 = 0.0
        var db_acc: Float32 = 0.0
        for r in range(r_i):
            var idx = r * c_i + c
            var norm = (x[unsafe_offset=idx] - mean[unsafe_offset=r]) * rstd[unsafe_offset=r]
            var g = dout[unsafe_offset=idx]
            dw_acc += g * norm
            db_acc += g
        dweight[unsafe_offset=c] = dweight[unsafe_offset=c] + dw_acc
        comptime if has_bias:
            dbias[unsafe_offset=c] = dbias[unsafe_offset=c] + db_acc


def layernorm_fwd(
    ctx: DeviceContext,
    x: GpuTensor,
    weight: GpuTensor,
    bias: GpuTensor,
    mut out: GpuTensor,
    mut mean: GpuTensor,
    mut rstd: GpuTensor,
    rows: Int,
    cols: Int,
    eps: Float32 = 1e-5,
    has_bias: Bool = True,
) raises:
    """Run LayerNorm forward pass on `x[rows, cols]`."""
    if has_bias:
        ctx.enqueue_function[_layernorm_fwd_kernel[True]](
            x.device_buffer,
            weight.device_buffer,
            bias.device_buffer,
            out.device_buffer,
            mean.device_buffer,
            rstd.device_buffer,
            Int32(cols),
            eps,
            grid_dim=rows,
            block_dim=LN_BLOCK,
        )
    else:
        ctx.enqueue_function[_layernorm_fwd_kernel[False]](
            x.device_buffer,
            weight.device_buffer,
            bias.device_buffer,
            out.device_buffer,
            mean.device_buffer,
            rstd.device_buffer,
            Int32(cols),
            eps,
            grid_dim=rows,
            block_dim=LN_BLOCK,
        )


def layernorm_bwd(
    ctx: DeviceContext,
    dout: GpuTensor,
    x: GpuTensor,
    weight: GpuTensor,
    mean: GpuTensor,
    rstd: GpuTensor,
    mut dx: GpuTensor,
    mut dweight: GpuTensor,
    mut dbias: GpuTensor,
    rows: Int,
    cols: Int,
    has_bias: Bool = True,
) raises:
    """Run LayerNorm backward pass, accumulating into `dweight` and `dbias`."""
    ctx.enqueue_function[_layernorm_bwd_dx_kernel](
        dout.device_buffer,
        x.device_buffer,
        weight.device_buffer,
        mean.device_buffer,
        rstd.device_buffer,
        dx.device_buffer,
        Int32(cols),
        grid_dim=rows,
        block_dim=LN_BLOCK,
    )
    if has_bias:
        ctx.enqueue_function[_layernorm_bwd_dw_db_kernel[True]](
            dout.device_buffer,
            x.device_buffer,
            mean.device_buffer,
            rstd.device_buffer,
            dweight.device_buffer,
            dbias.device_buffer,
            Int32(rows),
            Int32(cols),
            grid_dim=ceildiv(cols, LN_BLOCK),
            block_dim=LN_BLOCK,
        )
    else:
        ctx.enqueue_function[_layernorm_bwd_dw_db_kernel[False]](
            dout.device_buffer,
            x.device_buffer,
            mean.device_buffer,
            rstd.device_buffer,
            dweight.device_buffer,
            dbias.device_buffer,
            Int32(rows),
            Int32(cols),
            grid_dim=ceildiv(cols, LN_BLOCK),
            block_dim=LN_BLOCK,
        )
