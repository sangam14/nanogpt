"""Fused softmax + cross-entropy loss forward and backward Metal GPU kernel.

For each position r in 0..(B*T):
  probs[r, v]   = softmax(logits[r, v])
  losses[r]     = -log(probs[r, targets[r]])
  dlogits[r, v] = (probs[r, v] - 1_{v == targets[r]}) / (B * T)
"""

from std.math import exp, log
from std.memory import stack_allocation
from max.gpu import block_idx, thread_idx, barrier
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.tensor import GpuTensor

comptime CE_BLOCK = 128


def _cross_entropy_fwd_bwd_kernel(
    logits: Pointer[Float32, ImmutAnyOrigin],
    targets: Pointer[Int32, ImmutAnyOrigin],
    probs: Pointer[Float32, MutAnyOrigin],
    dlogits: Pointer[Float32, MutAnyOrigin],
    losses: Pointer[Float32, MutAnyOrigin],
    V: Int32,
    inv_bt: Float32,
):
    var sdata = stack_allocation[
        CE_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var r = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var v_i = Int(V)
    var base = r * v_i

    # 1. Row-wise max for numerical stability
    var local_max: Float32 = -1e30
    var v = tid
    while v < v_i:
        var val = logits[unsafe_offset = base + v]
        if val > local_max:
            local_max = val
        v += CE_BLOCK
    sdata[unsafe_offset=tid] = local_max
    barrier()

    var stride = CE_BLOCK // 2
    while stride > 0:
        if tid < stride:
            var other = sdata[unsafe_offset = tid + stride]
            if other > sdata[unsafe_offset=tid]:
                sdata[unsafe_offset=tid] = other
        barrier()
        stride //= 2
    var row_max = sdata[unsafe_offset=0]
    barrier()

    # 2. Exp and sum
    var local_sum: Float32 = 0.0
    v = tid
    while v < v_i:
        var e = exp(logits[unsafe_offset = base + v] - row_max)
        probs[unsafe_offset = base + v] = e
        local_sum += e
        v += CE_BLOCK
    sdata[unsafe_offset=tid] = local_sum
    barrier()

    stride = CE_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
            )
        barrier()
        stride //= 2
    var inv_sum = Float32(1.0) / sdata[unsafe_offset=0]
    barrier()

    # 3. Normalize probs, compute dlogits, and record target loss
    if tid == 0:
        losses[unsafe_offset=r] = 0.0
    var tgt = Int(targets[unsafe_offset=r])
    v = tid
    while v < v_i:
        var p = probs[unsafe_offset = base + v] * inv_sum
        probs[unsafe_offset = base + v] = p
        var indicator = Float32(1.0) if v == tgt else Float32(0.0)
        dlogits[unsafe_offset = base + v] = (p - indicator) * inv_bt
        if v == tgt:
            var clamped = p if p > Float32(1e-30) else Float32(1e-30)
            losses[unsafe_offset=r] = -log(clamped)
        v += CE_BLOCK


def _cross_entropy_inplace_kernel(
    logits_and_dlogits: Pointer[Float32, MutAnyOrigin],
    targets: Pointer[Int32, ImmutAnyOrigin],
    losses: Pointer[Float32, MutAnyOrigin],
    V: Int32,
    inv_bt: Float32,
):
    """In-place fused softmax + cross-entropy: reads logits, writes dlogits in-place."""
    var sdata = stack_allocation[
        CE_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var r = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var v_i = Int(V)
    var base = r * v_i

    var local_max: Float32 = -1e30
    var v = tid
    while v < v_i:
        var val = logits_and_dlogits[unsafe_offset = base + v]
        if val > local_max:
            local_max = val
        v += CE_BLOCK
    sdata[unsafe_offset=tid] = local_max
    barrier()

    var stride = CE_BLOCK // 2
    while stride > 0:
        if tid < stride:
            var other = sdata[unsafe_offset = tid + stride]
            if other > sdata[unsafe_offset=tid]:
                sdata[unsafe_offset=tid] = other
        barrier()
        stride //= 2
    var row_max = sdata[unsafe_offset=0]
    barrier()

    var local_sum: Float32 = 0.0
    v = tid
    while v < v_i:
        var e = exp(logits_and_dlogits[unsafe_offset = base + v] - row_max)
        logits_and_dlogits[unsafe_offset = base + v] = e
        local_sum += e
        v += CE_BLOCK
    sdata[unsafe_offset=tid] = local_sum
    barrier()

    stride = CE_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
            )
        barrier()
        stride //= 2
    var inv_sum = Float32(1.0) / sdata[unsafe_offset=0]
    barrier()

    if tid == 0:
        losses[unsafe_offset=r] = 0.0
    var tgt = Int(targets[unsafe_offset=r])
    v = tid
    while v < v_i:
        var p = logits_and_dlogits[unsafe_offset = base + v] * inv_sum
        var indicator = Float32(1.0) if v == tgt else Float32(0.0)
        logits_and_dlogits[unsafe_offset = base + v] = (p - indicator) * inv_bt
        if v == tgt:
            var clamped = p if p > Float32(1e-30) else Float32(1e-30)
            losses[unsafe_offset=r] = -log(clamped)
        v += CE_BLOCK


def cross_entropy_fwd_bwd_inplace(
    ctx: DeviceContext,
    mut logits: GpuTensor,
    targets_gpu: DeviceBuffer[DType.int32],
    B: Int,
    T: Int,
    V: Int,
) raises -> Float32:
    """In-place fused softmax + cross-entropy, overwriting `logits` with `dlogits`."""
    var bt = B * T
    var inv_bt = Float32(1.0) / Float32(bt)
    var losses_dev = ctx.enqueue_create_buffer[DType.float32](bt)
    var losses_host = ctx.enqueue_create_host_buffer[DType.float32](bt)

    ctx.enqueue_function[_cross_entropy_inplace_kernel](
        logits.device_buffer,
        targets_gpu,
        losses_dev,
        Int32(V),
        inv_bt,
        grid_dim=bt,
        block_dim=CE_BLOCK,
    )
    ctx.enqueue_copy(losses_host, losses_dev)
    ctx.synchronize()

    var total_loss: Float32 = 0.0
    for i in range(bt):
        total_loss += losses_host[i]
    return total_loss * inv_bt


def cross_entropy_fwd_bwd(
    ctx: DeviceContext,
    logits: GpuTensor,
    targets_gpu: DeviceBuffer[DType.int32],
    mut probs: GpuTensor,
    mut dlogits: GpuTensor,
    B: Int,
    T: Int,
    V: Int,
) raises -> Float32:
    """Compute fused softmax + cross-entropy loss and `dlogits`, returning mean loss."""
    var bt = B * T
    var inv_bt = Float32(1.0) / Float32(bt)
    var losses_dev = ctx.enqueue_create_buffer[DType.float32](bt)
    var losses_host = ctx.enqueue_create_host_buffer[DType.float32](bt)

    ctx.enqueue_function[_cross_entropy_fwd_bwd_kernel](
        logits.device_buffer,
        targets_gpu,
        probs.device_buffer,
        dlogits.device_buffer,
        losses_dev,
        Int32(V),
        inv_bt,
        grid_dim=bt,
        block_dim=CE_BLOCK,
    )
    ctx.enqueue_copy(losses_host, losses_dev)
    ctx.synchronize()

    var total_loss: Float32 = 0.0
    for i in range(bt):
        total_loss += losses_host[i]
    return total_loss * inv_bt
