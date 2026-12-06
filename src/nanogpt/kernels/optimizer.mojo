"""AdamW optimizer and gradient norm/scaling Metal GPU kernels."""

from std.math import ceildiv, sqrt
from std.memory import stack_allocation
from max.gpu import block_idx, block_dim, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.tensor import GpuTensor

comptime OPT_BLOCK = 256


def _norm_sq_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    partial: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var sdata = stack_allocation[
        OPT_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var tid = Int(thread_idx.x)
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var n_i = Int(n)

    var local_sq: Float32 = 0.0
    var idx = gid
    var stride_grid = Int(OPT_BLOCK) * 64
    while idx < n_i:
        var v = x[unsafe_offset=idx]
        local_sq += v * v
        idx += stride_grid
    sdata[unsafe_offset=tid] = local_sq
    barrier()

    var s = OPT_BLOCK // 2
    while s > 0:
        if tid < s:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + s]
            )
        barrier()
        s //= 2

    if tid == 0:
        partial[unsafe_offset = Int(block_idx.x)] = sdata[unsafe_offset=0]


def _norm_sq_single_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    out_buf: Pointer[Float32, MutAnyOrigin],
    slot_idx: Int32,
    n: Int32,
):
    """Reduce `sum(x^2)` in one threadgroup and write scalar result to `out_buf[slot_idx]`."""
    var sdata = stack_allocation[
        OPT_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var tid = Int(thread_idx.x)
    var n_i = Int(n)

    var local_sq: Float32 = 0.0
    var idx = tid
    while idx < n_i:
        var v = x[unsafe_offset=idx]
        local_sq += v * v
        idx += OPT_BLOCK
    sdata[unsafe_offset=tid] = local_sq
    barrier()

    var s = OPT_BLOCK // 2
    while s > 0:
        if tid < s:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + s]
            )
        barrier()
        s //= 2

    if tid == 0:
        out_buf[unsafe_offset = Int(slot_idx)] = sdata[unsafe_offset=0]


def _scale_kernel(
    x: Pointer[Float32, MutAnyOrigin],
    scale: Float32,
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        x[unsafe_offset=idx] = x[unsafe_offset=idx] * scale


def _adamw_kernel(
    param: Pointer[Float32, MutAnyOrigin],
    grad: Pointer[Float32, ImmutAnyOrigin],
    m: Pointer[Float32, MutAnyOrigin],
    v: Pointer[Float32, MutAnyOrigin],
    n: Int32,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    inv_bc1: Float32,
    inv_bc2: Float32,
    eps: Float32,
    weight_decay: Float32,
):
    """Update `param`, first moment `m`, and second moment `v` in-place."""
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        var g = grad[unsafe_offset=idx]
        var m_val = beta1 * m[unsafe_offset=idx] + (Float32(1.0) - beta1) * g
        var v_val = beta2 * v[unsafe_offset=idx] + (Float32(1.0) - beta2) * g * g
        m[unsafe_offset=idx] = m_val
        v[unsafe_offset=idx] = v_val
        var m_hat = m_val * inv_bc1
        var v_hat = v_val * inv_bc2
        var p_val = param[unsafe_offset=idx]
        param[unsafe_offset=idx] = (
            p_val * (Float32(1.0) - lr * weight_decay)
            - lr * m_hat / (sqrt(v_hat) + eps)
        )


def grad_norm_sq(ctx: DeviceContext, tensor: GpuTensor) raises -> Float32:
    """Compute sum of squares of all elements in `tensor` on the GPU."""
    var n = tensor.numel()
    comptime NUM_BLOCKS = 64
    var partial_dev = ctx.enqueue_create_buffer[DType.float32](NUM_BLOCKS)
    var partial_host = ctx.enqueue_create_host_buffer[DType.float32](NUM_BLOCKS)

    ctx.enqueue_function[_norm_sq_kernel](
        tensor.device_buffer,
        partial_dev,
        Int32(n),
        grid_dim=NUM_BLOCKS,
        block_dim=OPT_BLOCK,
    )
    ctx.enqueue_copy(partial_host, partial_dev)
    ctx.synchronize()

    var total: Float32 = 0.0
    for i in range(NUM_BLOCKS):
        total += partial_host[i]
    return total


def grad_norm_sq_into(
    ctx: DeviceContext,
    tensor: GpuTensor,
    mut out_buf: GpuTensor,
    slot_idx: Int,
) raises:
    """Enqueue `sum(tensor^2)` into `out_buf[slot_idx]` without synchronizing."""
    ctx.enqueue_function[_norm_sq_single_kernel](
        tensor.device_buffer,
        out_buf.device_buffer,
        Int32(slot_idx),
        Int32(tensor.numel()),
        grid_dim=1,
        block_dim=OPT_BLOCK,
    )


def scale_tensor(
    ctx: DeviceContext, mut tensor: GpuTensor, scale: Float32
) raises:
    """Multiply all elements of `tensor` by `scale` in-place on the GPU."""
    var n = tensor.numel()
    ctx.enqueue_function[_scale_kernel](
        tensor.device_buffer,
        scale,
        Int32(n),
        grid_dim=ceildiv(n, OPT_BLOCK),
        block_dim=OPT_BLOCK,
    )


def adamw_step(
    ctx: DeviceContext,
    mut param: GpuTensor,
    grad: GpuTensor,
    mut m: GpuTensor,
    mut v: GpuTensor,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    step: Int,
) raises:
    """Execute one decoupled AdamW step on `param` using `grad`, `m`, `v`."""
    var n = param.numel()
    var inv_bc1 = Float32(1.0) / (Float32(1.0) - beta1 ** Float32(step))
    var inv_bc2 = Float32(1.0) / (Float32(1.0) - beta2 ** Float32(step))
    ctx.enqueue_function[_adamw_kernel](
        param.device_buffer,
        grad.device_buffer,
        m.device_buffer,
        v.device_buffer,
        Int32(n),
        lr,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        weight_decay,
        grid_dim=ceildiv(n, OPT_BLOCK),
        block_dim=OPT_BLOCK,
    )
