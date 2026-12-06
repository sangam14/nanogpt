"""Causal scaled softmax forward and backward Metal GPU kernels.

For each (b, h, row) in [0..B*n_head*T):
  Forward:
    probs[row, c] = softmax(scores[row, c] * scale)  for c <= row
    probs[row, c] = 0.0                              for c >  row (causal mask)
  Backward:
    dot = sum_{c <= row} probs[row, c] * dprobs[row, c]
    dscores[row, c] = probs[row, c] * (dprobs[row, c] - dot) * scale  for c <= row
    dscores[row, c] = 0.0                                              for c >  row
"""

from std.math import exp
from std.memory import stack_allocation
from max.gpu import block_idx, thread_idx, barrier
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.tensor import GpuTensor

comptime ATT_BLOCK = 128


def _softmax_fwd_kernel[
    causal: Bool
](
    scores: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, MutAnyOrigin],
    T: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[
        ATT_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var bh_row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var t_i = Int(T)
    var row = bh_row % t_i
    var base = bh_row * t_i
    var max_col = row if causal else (t_i - 1)

    # 1. Row-wise max over c <= max_col
    var local_max: Float32 = -1e30
    var c = tid
    while c <= max_col:
        var v = scores[unsafe_offset = base + c] * scale
        if v > local_max:
            local_max = v
        c += ATT_BLOCK
    sdata[unsafe_offset=tid] = local_max
    barrier()

    var stride = ATT_BLOCK // 2
    while stride > 0:
        if tid < stride:
            var other = sdata[unsafe_offset = tid + stride]
            if other > sdata[unsafe_offset=tid]:
                sdata[unsafe_offset=tid] = other
        barrier()
        stride //= 2
    var row_max = sdata[unsafe_offset=0]
    barrier()

    # 2. Exp and sum over c <= max_col
    var local_sum: Float32 = 0.0
    c = tid
    while c < t_i:
        if c <= max_col:
            var e = exp(scores[unsafe_offset = base + c] * scale - row_max)
            probs[unsafe_offset = base + c] = e
            local_sum += e
        else:
            probs[unsafe_offset = base + c] = 0.0
        c += ATT_BLOCK
    sdata[unsafe_offset=tid] = local_sum
    barrier()

    stride = ATT_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
            )
        barrier()
        stride //= 2
    var inv_sum = Float32(1.0) / sdata[unsafe_offset=0]
    barrier()

    # 3. Normalize
    c = tid
    while c <= max_col:
        probs[unsafe_offset = base + c] = probs[unsafe_offset = base + c] * inv_sum
        c += ATT_BLOCK


def _softmax_bwd_kernel[
    causal: Bool
](
    dprobs: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, ImmutAnyOrigin],
    dscores: Pointer[Float32, MutAnyOrigin],
    T: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[
        ATT_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var bh_row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var t_i = Int(T)
    var row = bh_row % t_i
    var base = bh_row * t_i
    var max_col = row if causal else (t_i - 1)

    var local_dot: Float32 = 0.0
    var c = tid
    while c <= max_col:
        local_dot += probs[unsafe_offset = base + c] * dprobs[unsafe_offset = base + c]
        c += ATT_BLOCK
    sdata[unsafe_offset=tid] = local_dot
    barrier()

    var stride = ATT_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
            )
        barrier()
        stride //= 2
    var dot = sdata[unsafe_offset=0]
    barrier()

    c = tid
    while c < t_i:
        if c <= max_col:
            dscores[unsafe_offset = base + c] = (
                probs[unsafe_offset = base + c]
                * (dprobs[unsafe_offset = base + c] - dot)
                * scale
            )
        else:
            dscores[unsafe_offset = base + c] = 0.0
        c += ATT_BLOCK


def causal_softmax_fwd(
    ctx: DeviceContext,
    scores: GpuTensor,
    mut probs: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    scale: Float32,
) raises:
    """Compute causal scaled softmax forward pass on `[B, n_head, T, T]`."""
    ctx.enqueue_function[_softmax_fwd_kernel[True]](
        scores.device_buffer,
        probs.device_buffer,
        Int32(T),
        scale,
        grid_dim=B * n_head * T,
        block_dim=ATT_BLOCK,
    )


def causal_softmax_bwd(
    ctx: DeviceContext,
    dprobs: GpuTensor,
    probs: GpuTensor,
    mut dscores: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    scale: Float32,
) raises:
    """Compute causal scaled softmax backward pass on `[B, n_head, T, T]`."""
    ctx.enqueue_function[_softmax_bwd_kernel[True]](
        dprobs.device_buffer,
        probs.device_buffer,
        dscores.device_buffer,
        Int32(T),
        scale,
        grid_dim=B * n_head * T,
        block_dim=ATT_BLOCK,
    )


def softmax_fwd(
    ctx: DeviceContext,
    scores: GpuTensor,
    mut probs: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    scale: Float32,
) raises:
    """Compute bidirectional (non-causal) scaled softmax forward pass on `[B, n_head, T, T]`."""
    ctx.enqueue_function[_softmax_fwd_kernel[False]](
        scores.device_buffer,
        probs.device_buffer,
        Int32(T),
        scale,
        grid_dim=B * n_head * T,
        block_dim=ATT_BLOCK,
    )


def softmax_bwd(
    ctx: DeviceContext,
    dprobs: GpuTensor,
    probs: GpuTensor,
    mut dscores: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    scale: Float32,
) raises:
    """Compute bidirectional (non-causal) scaled softmax backward pass on `[B, n_head, T, T]`."""
    ctx.enqueue_function[_softmax_bwd_kernel[False]](
        dprobs.device_buffer,
        probs.device_buffer,
        dscores.device_buffer,
        Int32(T),
        scale,
        grid_dim=B * n_head * T,
        block_dim=ATT_BLOCK,
    )


def _doc_causal_softmax_fwd_kernel(
    scores: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, MutAnyOrigin],
    doc_ids: Pointer[Int32, ImmutAnyOrigin],
    n_head: Int32,
    T: Int32,
    scale: Float32,
):
    """Causal softmax masked by document ID: only attends where `doc_ids[b, c] == doc_ids[b, r]` and `c <= r`."""
    var sdata = stack_allocation[
        ATT_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var bh_row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var t_i = Int(T)
    var h_i = Int(n_head)
    var row = bh_row % t_i
    var bh = bh_row // t_i
    var b = bh // h_i
    var doc_base = b * t_i
    var row_doc = doc_ids[unsafe_offset = doc_base + row]
    var base = bh_row * t_i

    var local_max = Float32(-1e30)
    var c = tid
    while c <= row:
        if doc_ids[unsafe_offset = doc_base + c] == row_doc:
            var v = scores[unsafe_offset = base + c] * scale
            if v > local_max:
                local_max = v
        c += ATT_BLOCK
    sdata[unsafe_offset=tid] = local_max
    barrier()

    var stride = ATT_BLOCK // 2
    while stride > 0:
        if tid < stride:
            var other = sdata[unsafe_offset = tid + stride]
            if other > sdata[unsafe_offset=tid]:
                sdata[unsafe_offset=tid] = other
        barrier()
        stride //= 2
    var row_max = sdata[unsafe_offset=0]
    barrier()

    var local_sum = Float32(0.0)
    c = tid
    while c < t_i:
        if c <= row and doc_ids[unsafe_offset = doc_base + c] == row_doc:
            var e = exp(scores[unsafe_offset = base + c] * scale - row_max)
            probs[unsafe_offset = base + c] = e
            local_sum += e
        else:
            probs[unsafe_offset = base + c] = 0.0
        c += ATT_BLOCK
    sdata[unsafe_offset=tid] = local_sum
    barrier()

    stride = ATT_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
            )
        barrier()
        stride //= 2
    var inv_sum = Float32(1.0) / sdata[unsafe_offset=0]
    barrier()

    c = tid
    while c <= row:
        if doc_ids[unsafe_offset = doc_base + c] == row_doc:
            probs[unsafe_offset = base + c] = probs[unsafe_offset = base + c] * inv_sum
        c += ATT_BLOCK


def _doc_causal_softmax_bwd_kernel(
    dprobs: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, ImmutAnyOrigin],
    dscores: Pointer[Float32, MutAnyOrigin],
    doc_ids: Pointer[Int32, ImmutAnyOrigin],
    n_head: Int32,
    T: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[
        ATT_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var bh_row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var t_i = Int(T)
    var h_i = Int(n_head)
    var row = bh_row % t_i
    var bh = bh_row // t_i
    var b = bh // h_i
    var doc_base = b * t_i
    var row_doc = doc_ids[unsafe_offset = doc_base + row]
    var base = bh_row * t_i

    var local_dot = Float32(0.0)
    var c = tid
    while c <= row:
        if doc_ids[unsafe_offset = doc_base + c] == row_doc:
            local_dot += probs[unsafe_offset = base + c] * dprobs[unsafe_offset = base + c]
        c += ATT_BLOCK
    sdata[unsafe_offset=tid] = local_dot
    barrier()

    var stride = ATT_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = (
                sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
            )
        barrier()
        stride //= 2
    var dot = sdata[unsafe_offset=0]
    barrier()

    c = tid
    while c < t_i:
        if c <= row and doc_ids[unsafe_offset = doc_base + c] == row_doc:
            dscores[unsafe_offset = base + c] = (
                probs[unsafe_offset = base + c]
                * (dprobs[unsafe_offset = base + c] - dot)
                * scale
            )
        else:
            dscores[unsafe_offset = base + c] = 0.0
        c += ATT_BLOCK


def doc_causal_softmax_fwd(
    ctx: DeviceContext,
    scores: GpuTensor,
    mut probs: GpuTensor,
    doc_ids: DeviceBuffer[DType.int32],
    B: Int,
    n_head: Int,
    T: Int,
    scale: Float32,
) raises:
    """Compute document-masked causal scaled softmax forward pass."""
    ctx.enqueue_function[_doc_causal_softmax_fwd_kernel](
        scores.device_buffer,
        probs.device_buffer,
        doc_ids,
        Int32(n_head),
        Int32(T),
        scale,
        grid_dim=B * n_head * T,
        block_dim=ATT_BLOCK,
    )


def doc_causal_softmax_bwd(
    ctx: DeviceContext,
    dprobs: GpuTensor,
    probs: GpuTensor,
    mut dscores: GpuTensor,
    doc_ids: DeviceBuffer[DType.int32],
    B: Int,
    n_head: Int,
    T: Int,
    scale: Float32,
) raises:
    """Compute document-masked causal scaled softmax backward pass."""
    ctx.enqueue_function[_doc_causal_softmax_bwd_kernel](
        dprobs.device_buffer,
        probs.device_buffer,
        dscores.device_buffer,
        doc_ids,
        Int32(n_head),
        Int32(T),
        scale,
        grid_dim=B * n_head * T,
        block_dim=ATT_BLOCK,
    )
