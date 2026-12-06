"""Modern Attention Variants on Apple Silicon Metal GPU:

1. Grouped-Query Attention (GQA, Ainslie et al. 2023, arXiv:2305.13245)
"""

from std.math import ceildiv, exp
from std.memory import stack_allocation
from max.gpu import block_idx, block_dim, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.tensor import GpuTensor

comptime AV_BLOCK = 128


def _gqa_fwd_kernel(
    q: Pointer[Float32, ImmutAnyOrigin],
    k: Pointer[Float32, ImmutAnyOrigin],
    v: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    probs: Pointer[Float32, MutAnyOrigin],
    H: Int32,
    HKV: Int32,
    T: Int32,
    hs: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[AV_BLOCK, Float32, address_space = AddressSpace.SHARED]()
    var bh_row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var h_i = Int(H)
    var hkv_i = Int(HKV)
    var t_i = Int(T)
    var hs_i = Int(hs)
    var group_size = h_i // hkv_i

    var r = bh_row % t_i
    var bh = bh_row // t_i
    var h = bh % h_i
    var b = bh // h_i
    var hkv = h // group_size

    var q_row_base = (bh * t_i + r) * hs_i
    var kv_base = (b * hkv_i + hkv) * t_i * hs_i
    var p_base = bh_row * t_i

    var local_max = Float32(-1e30)
    var c = tid
    while c <= r:
        var dot = Float32(0.0)
        for d in range(hs_i):
            dot += q[unsafe_offset = q_row_base + d] * k[unsafe_offset = kv_base + c * hs_i + d]
        var sc = dot * scale
        if sc > local_max:
            local_max = sc
        c += AV_BLOCK
    sdata[unsafe_offset=tid] = local_max
    barrier()

    var stride = AV_BLOCK // 2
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
        if c <= r:
            var dot = Float32(0.0)
            for d in range(hs_i):
                dot += q[unsafe_offset = q_row_base + d] * k[unsafe_offset = kv_base + c * hs_i + d]
            var e = exp(dot * scale - row_max)
            probs[unsafe_offset = p_base + c] = e
            local_sum += e
        else:
            probs[unsafe_offset = p_base + c] = 0.0
        c += AV_BLOCK
    sdata[unsafe_offset=tid] = local_sum
    barrier()

    stride = AV_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
        barrier()
        stride //= 2
    var inv_sum = Float32(1.0) / sdata[unsafe_offset=0]
    barrier()

    c = tid
    while c <= r:
        probs[unsafe_offset = p_base + c] = probs[unsafe_offset = p_base + c] * inv_sum
        c += AV_BLOCK
    barrier()

    var d_idx = tid
    while d_idx < hs_i:
        var acc = Float32(0.0)
        for ci in range(r + 1):
            acc += probs[unsafe_offset = p_base + ci] * v[unsafe_offset = kv_base + ci * hs_i + d_idx]
        out_ptr[unsafe_offset = q_row_base + d_idx] = acc
        d_idx += AV_BLOCK


def _gqa_bwd_dq_dscores_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    k: Pointer[Float32, ImmutAnyOrigin],
    v: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, ImmutAnyOrigin],
    dq: Pointer[Float32, MutAnyOrigin],
    dscores: Pointer[Float32, MutAnyOrigin],
    H: Int32,
    HKV: Int32,
    T: Int32,
    hs: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[AV_BLOCK, Float32, address_space = AddressSpace.SHARED]()
    var bh_row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var h_i = Int(H)
    var hkv_i = Int(HKV)
    var t_i = Int(T)
    var hs_i = Int(hs)
    var group_size = h_i // hkv_i

    var r = bh_row % t_i
    var bh = bh_row // t_i
    var h = bh % h_i
    var b = bh // h_i
    var hkv = h // group_size

    var q_row_base = (bh * t_i + r) * hs_i
    var kv_base = (b * hkv_i + hkv) * t_i * hs_i
    var p_base = bh_row * t_i

    var local_dot = Float32(0.0)
    var c = tid
    while c <= r:
        var dp = Float32(0.0)
        for d in range(hs_i):
            dp += dout[unsafe_offset = q_row_base + d] * v[unsafe_offset = kv_base + c * hs_i + d]
        local_dot += probs[unsafe_offset = p_base + c] * dp
        c += AV_BLOCK
    sdata[unsafe_offset=tid] = local_dot
    barrier()

    var stride = AV_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
        barrier()
        stride //= 2
    var dot = sdata[unsafe_offset=0]
    barrier()

    c = tid
    while c < t_i:
        if c <= r:
            var dp = Float32(0.0)
            for d in range(hs_i):
                dp += dout[unsafe_offset = q_row_base + d] * v[unsafe_offset = kv_base + c * hs_i + d]
            dscores[unsafe_offset = p_base + c] = probs[unsafe_offset = p_base + c] * (dp - dot) * scale
        else:
            dscores[unsafe_offset = p_base + c] = 0.0
        c += AV_BLOCK
    barrier()

    var d_idx = tid
    while d_idx < hs_i:
        var acc = Float32(0.0)
        for ci in range(r + 1):
            acc += dscores[unsafe_offset = p_base + ci] * k[unsafe_offset = kv_base + ci * hs_i + d_idx]
        dq[unsafe_offset = q_row_base + d_idx] = acc
        d_idx += AV_BLOCK


def _gqa_bwd_dk_dv_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    q: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, ImmutAnyOrigin],
    dscores: Pointer[Float32, ImmutAnyOrigin],
    dk: Pointer[Float32, MutAnyOrigin],
    dv: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    H: Int32,
    HKV: Int32,
    T: Int32,
    hs: Int32,
):
    """One thread per (b, hkv, c, d) accumulating across all `h` in the KV group and `r >= c`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var h_i = Int(H)
    var hkv_i = Int(HKV)
    var t_i = Int(T)
    var hs_i = Int(hs)
    var total_kv = Int(B) * hkv_i * t_i * hs_i
    if gid >= total_kv:
        return
    var group_size = h_i // hkv_i

    var d = gid % hs_i
    var tmp = gid // hs_i
    var c = tmp % t_i
    var bhkv = tmp // t_i
    var hkv = bhkv % hkv_i
    var b = bhkv // hkv_i

    var dk_acc = Float32(0.0)
    var dv_acc = Float32(0.0)
    for g in range(group_size):
        var h = hkv * group_size + g
        var bh = b * h_i + h
        for r in range(c, t_i):
            var p_idx = (bh * t_i + r) * t_i + c
            var q_idx = (bh * t_i + r) * hs_i + d
            dk_acc += dscores[unsafe_offset=p_idx] * q[unsafe_offset=q_idx]
            dv_acc += probs[unsafe_offset=p_idx] * dout[unsafe_offset=q_idx]
    dk[unsafe_offset=gid] = dk[unsafe_offset=gid] + dk_acc
    dv[unsafe_offset=gid] = dv[unsafe_offset=gid] + dv_acc


def gqa_fwd(
    ctx: DeviceContext,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    mut out: GpuTensor,
    mut probs: GpuTensor,
    B: Int,
    n_head: Int,
    n_kv_head: Int,
    T: Int,
    hs: Int,
    scale: Float32,
) raises:
    """Grouped-Query Attention forward pass."""
    ctx.enqueue_function[_gqa_fwd_kernel](
        q.device_buffer,
        k.device_buffer,
        v.device_buffer,
        out.device_buffer,
        probs.device_buffer,
        Int32(n_head),
        Int32(n_kv_head),
        Int32(T),
        Int32(hs),
        scale,
        grid_dim=B * n_head * T,
        block_dim=AV_BLOCK,
    )


def gqa_bwd(
    ctx: DeviceContext,
    dout: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    probs: GpuTensor,
    mut dq: GpuTensor,
    mut dk: GpuTensor,
    mut dv: GpuTensor,
    B: Int,
    n_head: Int,
    n_kv_head: Int,
    T: Int,
    hs: Int,
    scale: Float32,
) raises:
    """Grouped-Query Attention backward pass."""
    var dscores = GpuTensor.zeros(ctx, B * n_head, T, T)
    ctx.enqueue_function[_gqa_bwd_dq_dscores_kernel](
        dout.device_buffer,
        k.device_buffer,
        v.device_buffer,
        probs.device_buffer,
        dq.device_buffer,
        dscores.device_buffer,
        Int32(n_head),
        Int32(n_kv_head),
        Int32(T),
        Int32(hs),
        scale,
        grid_dim=B * n_head * T,
        block_dim=AV_BLOCK,
    )
    var total_kv = B * n_kv_head * T * hs
    ctx.enqueue_function[_gqa_bwd_dk_dv_kernel](
        dout.device_buffer,
        q.device_buffer,
        probs.device_buffer,
        dscores.device_buffer,
        dk.device_buffer,
        dv.device_buffer,
        Int32(B),
        Int32(n_head),
        Int32(n_kv_head),
        Int32(T),
        Int32(hs),
        grid_dim=ceildiv(total_kv, AV_BLOCK),
        block_dim=AV_BLOCK,
    )
