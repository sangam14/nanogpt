"""Modern Attention Variants on Apple Silicon Metal GPU:

1. Grouped-Query Attention (GQA, Ainslie et al. 2023, arXiv:2305.13245)
2. Cross-Attention (Vaswani et al. 2017, arXiv:1706.03762)
3. Sparse Attention (Child et al. 2019, arXiv:1904.10509)
4. Linear Attention (Katharopoulos et al. 2020, arXiv:2006.16236)
5. Multi-Head Latent Attention (MLA, DeepSeek-V2 2024, arXiv:2405.04434)
"""

from std.math import ceildiv, exp
from std.memory import stack_allocation
from max.gpu import block_idx, block_dim, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn
from nanogpt.kernels.attention import causal_softmax_fwd, causal_softmax_bwd
from nanogpt.kernels.elementwise import add_inplace
from nanogpt.model import _heads_split_kernel, _heads_merge_kernel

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


# ---------------------------------------------------------------------------
# 2. Cross-Attention (rectangular TQ x TKV, non-causal)
# ---------------------------------------------------------------------------


def _cross_softmax_fwd_kernel(
    scores: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, MutAnyOrigin],
    TKV: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[AV_BLOCK, Float32, address_space = AddressSpace.SHARED]()
    var r = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var tkv_i = Int(TKV)
    var base = r * tkv_i

    var local_max = Float32(-1e30)
    var c = tid
    while c < tkv_i:
        var v = scores[unsafe_offset = base + c] * scale
        if v > local_max:
            local_max = v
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
    while c < tkv_i:
        var e = exp(scores[unsafe_offset = base + c] * scale - row_max)
        probs[unsafe_offset = base + c] = e
        local_sum += e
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
    while c < tkv_i:
        probs[unsafe_offset = base + c] = probs[unsafe_offset = base + c] * inv_sum
        c += AV_BLOCK


def _cross_softmax_bwd_kernel(
    dprobs: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, ImmutAnyOrigin],
    dscores: Pointer[Float32, MutAnyOrigin],
    TKV: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[AV_BLOCK, Float32, address_space = AddressSpace.SHARED]()
    var r = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var tkv_i = Int(TKV)
    var base = r * tkv_i

    var local_dot = Float32(0.0)
    var c = tid
    while c < tkv_i:
        local_dot += probs[unsafe_offset = base + c] * dprobs[unsafe_offset = base + c]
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
    while c < tkv_i:
        dscores[unsafe_offset = base + c] = (
            probs[unsafe_offset = base + c] * (dprobs[unsafe_offset = base + c] - dot) * scale
        )
        c += AV_BLOCK


def cross_attention_fwd(
    ctx: DeviceContext,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    mut out: GpuTensor,
    mut probs: GpuTensor,
    B: Int,
    n_head: Int,
    T_q: Int,
    T_kv: Int,
    hs: Int,
    scale: Float32,
) raises:
    """Cross-Attention forward: `Q[B*H, T_q, hs]`, `K,V[B*H, T_kv, hs]` -> `out[B*H, T_q, hs]`."""
    var scores = GpuTensor.zeros(ctx, B * n_head, T_q, T_kv)
    matmul_nt(ctx, q, k, scores, T_q, T_kv, hs, B * n_head)
    ctx.enqueue_function[_cross_softmax_fwd_kernel](
        scores.device_buffer,
        probs.device_buffer,
        Int32(T_kv),
        scale,
        grid_dim=B * n_head * T_q,
        block_dim=AV_BLOCK,
    )
    matmul_nn(ctx, probs, v, out, T_q, hs, T_kv, B * n_head)


def cross_attention_bwd(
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
    T_q: Int,
    T_kv: Int,
    hs: Int,
    scale: Float32,
) raises:
    """Cross-Attention backward pass."""
    var dprobs = GpuTensor.zeros(ctx, B * n_head, T_q, T_kv)
    var dscores = GpuTensor.zeros(ctx, B * n_head, T_q, T_kv)
    matmul_nt(ctx, dout, v, dprobs, T_q, T_kv, hs, B * n_head)
    matmul_tn(ctx, probs, dout, dv, T_kv, hs, T_q, B * n_head, False)
    ctx.enqueue_function[_cross_softmax_bwd_kernel](
        dprobs.device_buffer,
        probs.device_buffer,
        dscores.device_buffer,
        Int32(T_kv),
        scale,
        grid_dim=B * n_head * T_q,
        block_dim=AV_BLOCK,
    )
    matmul_nn(ctx, dscores, k, dq, T_q, hs, T_kv, B * n_head)
    matmul_tn(ctx, dscores, q, dk, T_kv, hs, T_q, B * n_head, False)


# ---------------------------------------------------------------------------
# 3. Sparse Attention (Causal Local Window + Strided Global)
# ---------------------------------------------------------------------------


def _sparse_softmax_fwd_kernel(
    scores: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, MutAnyOrigin],
    T: Int32,
    window: Int32,
    stride_k: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[AV_BLOCK, Float32, address_space = AddressSpace.SHARED]()
    var bh_row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var t_i = Int(T)
    var w_i = Int(window)
    var st_i = Int(stride_k)
    var r = bh_row % t_i
    var base = bh_row * t_i

    var local_max = Float32(-1e30)
    var c = tid
    while c <= r:
        if (r - c) < w_i or (c % st_i == 0):
            var v = scores[unsafe_offset = base + c] * scale
            if v > local_max:
                local_max = v
        c += AV_BLOCK
    sdata[unsafe_offset=tid] = local_max
    barrier()

    var s = AV_BLOCK // 2
    while s > 0:
        if tid < s:
            var other = sdata[unsafe_offset = tid + s]
            if other > sdata[unsafe_offset=tid]:
                sdata[unsafe_offset=tid] = other
        barrier()
        s //= 2
    var row_max = sdata[unsafe_offset=0]
    barrier()

    var local_sum = Float32(0.0)
    c = tid
    while c < t_i:
        if c <= r and ((r - c) < w_i or (c % st_i == 0)):
            var e = exp(scores[unsafe_offset = base + c] * scale - row_max)
            probs[unsafe_offset = base + c] = e
            local_sum += e
        else:
            probs[unsafe_offset = base + c] = 0.0
        c += AV_BLOCK
    sdata[unsafe_offset=tid] = local_sum
    barrier()

    s = AV_BLOCK // 2
    while s > 0:
        if tid < s:
            sdata[unsafe_offset=tid] = sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + s]
        barrier()
        s //= 2
    var inv_sum = Float32(1.0) / sdata[unsafe_offset=0]
    barrier()

    c = tid
    while c <= r:
        if (r - c) < w_i or (c % st_i == 0):
            probs[unsafe_offset = base + c] = probs[unsafe_offset = base + c] * inv_sum
        c += AV_BLOCK


def _sparse_softmax_bwd_kernel(
    dprobs: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, ImmutAnyOrigin],
    dscores: Pointer[Float32, MutAnyOrigin],
    T: Int32,
    window: Int32,
    stride_k: Int32,
    scale: Float32,
):
    var sdata = stack_allocation[AV_BLOCK, Float32, address_space = AddressSpace.SHARED]()
    var bh_row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var t_i = Int(T)
    var w_i = Int(window)
    var st_i = Int(stride_k)
    var r = bh_row % t_i
    var base = bh_row * t_i

    var local_dot = Float32(0.0)
    var c = tid
    while c <= r:
        if (r - c) < w_i or (c % st_i == 0):
            local_dot += probs[unsafe_offset = base + c] * dprobs[unsafe_offset = base + c]
        c += AV_BLOCK
    sdata[unsafe_offset=tid] = local_dot
    barrier()

    var s = AV_BLOCK // 2
    while s > 0:
        if tid < s:
            sdata[unsafe_offset=tid] = sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + s]
        barrier()
        s //= 2
    var dot = sdata[unsafe_offset=0]
    barrier()

    c = tid
    while c < t_i:
        if c <= r and ((r - c) < w_i or (c % st_i == 0)):
            dscores[unsafe_offset = base + c] = (
                probs[unsafe_offset = base + c] * (dprobs[unsafe_offset = base + c] - dot) * scale
            )
        else:
            dscores[unsafe_offset = base + c] = 0.0
        c += AV_BLOCK


def sparse_attention_fwd(
    ctx: DeviceContext,
    scores: GpuTensor,
    mut probs: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    window: Int,
    stride: Int,
    scale: Float32,
) raises:
    """Sparse causal softmax (local window + strided global)."""
    ctx.enqueue_function[_sparse_softmax_fwd_kernel](
        scores.device_buffer,
        probs.device_buffer,
        Int32(T),
        Int32(window),
        Int32(stride),
        scale,
        grid_dim=B * n_head * T,
        block_dim=AV_BLOCK,
    )


def sparse_attention_bwd(
    ctx: DeviceContext,
    dprobs: GpuTensor,
    probs: GpuTensor,
    mut dscores: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    window: Int,
    stride: Int,
    scale: Float32,
) raises:
    """Sparse causal softmax backward pass."""
    ctx.enqueue_function[_sparse_softmax_bwd_kernel](
        dprobs.device_buffer,
        probs.device_buffer,
        dscores.device_buffer,
        Int32(T),
        Int32(window),
        Int32(stride),
        scale,
        grid_dim=B * n_head * T,
        block_dim=AV_BLOCK,
    )


# ---------------------------------------------------------------------------
# 4. Linear Attention (Katharopoulos et al. 2020, phi(x) = elu(x) + 1)
# ---------------------------------------------------------------------------


def _phi(x: Float32) -> Float32:
    return (x + Float32(1.0)) if x >= 0.0 else exp(x)


def _dphi(x: Float32) -> Float32:
    return Float32(1.0) if x >= 0.0 else exp(x)


def _linear_attn_fwd_kernel(
    q: Pointer[Float32, ImmutAnyOrigin],
    k: Pointer[Float32, ImmutAnyOrigin],
    v: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    BH: Int32,
    T: Int32,
    hs: Int32,
):
    """Causal O(T * hs^2) linear attention: 1 thread per (b, h), supports hs <= 64."""
    var bh = Int(block_idx.x * block_dim.x + thread_idx.x)
    if bh >= Int(BH):
        return
    var t_i = Int(T)
    var hs_i = Int(hs)
    var base = bh * t_i * hs_i

    comptime MAX_HS = 64
    var S = stack_allocation[MAX_HS * MAX_HS, Float32]()
    var Z = stack_allocation[MAX_HS, Float32]()
    for idx in range(hs_i):
        Z[unsafe_offset=idx] = 0.0
        for j in range(hs_i):
            S[unsafe_offset = idx * hs_i + j] = 0.0

    for t in range(t_i):
        var row = base + t * hs_i
        # Update S += phi(k_t)^T v_t, Z += phi(k_t)
        for i in range(hs_i):
            var pk = _phi(k[unsafe_offset = row + i])
            Z[unsafe_offset=i] += pk
            for j in range(hs_i):
                S[unsafe_offset = i * hs_i + j] += pk * v[unsafe_offset = row + j]

        # Compute denom = phi(q_t) . Z + eps
        var denom = Float32(1e-6)
        for i in range(hs_i):
            denom += _phi(q[unsafe_offset = row + i]) * Z[unsafe_offset=i]
        var inv_denom = Float32(1.0) / denom

        # Compute out_t[j] = (sum_i phi(q_t)[i] * S[i, j]) * inv_denom
        for j in range(hs_i):
            var num = Float32(0.0)
            for i in range(hs_i):
                num += _phi(q[unsafe_offset = row + i]) * S[unsafe_offset = i * hs_i + j]
            out_ptr[unsafe_offset = row + j] = num * inv_denom


def _linear_attn_bwd_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    q: Pointer[Float32, ImmutAnyOrigin],
    k: Pointer[Float32, ImmutAnyOrigin],
    v: Pointer[Float32, ImmutAnyOrigin],
    dq: Pointer[Float32, MutAnyOrigin],
    dk: Pointer[Float32, MutAnyOrigin],
    dv: Pointer[Float32, MutAnyOrigin],
    BH: Int32,
    T: Int32,
    hs: Int32,
):
    """Exact reverse-mode scan for causal linear attention."""
    var bh = Int(block_idx.x * block_dim.x + thread_idx.x)
    if bh >= Int(BH):
        return
    var t_i = Int(T)
    var hs_i = Int(hs)
    var base = bh * t_i * hs_i

    comptime MAX_HS = 64
    var S = stack_allocation[MAX_HS * MAX_HS, Float32]()
    var Z = stack_allocation[MAX_HS, Float32]()
    var dS = stack_allocation[MAX_HS * MAX_HS, Float32]()
    var dZ = stack_allocation[MAX_HS, Float32]()
    for idx in range(hs_i):
        Z[unsafe_offset=idx] = 0.0
        dZ[unsafe_offset=idx] = 0.0
        for j in range(hs_i):
            S[unsafe_offset = idx * hs_i + j] = 0.0
            dS[unsafe_offset = idx * hs_i + j] = 0.0

    # First pass forward to get final S, Z
    for t in range(t_i):
        var row = base + t * hs_i
        for i in range(hs_i):
            var pk = _phi(k[unsafe_offset = row + i])
            Z[unsafe_offset=i] += pk
            for j in range(hs_i):
                S[unsafe_offset = i * hs_i + j] += pk * v[unsafe_offset = row + j]

    # Reverse pass t = T-1 .. 0
    for rev in range(t_i):
        var t = t_i - 1 - rev
        var row = base + t * hs_i

        var denom = Float32(1e-6)
        for i in range(hs_i):
            denom += _phi(q[unsafe_offset = row + i]) * Z[unsafe_offset=i]
        var inv_denom = Float32(1.0) / denom

        # out_t[j] = num[j] * inv_denom
        var d_inv_denom = Float32(0.0)
        for j in range(hs_i):
            var num_j = Float32(0.0)
            for i in range(hs_i):
                num_j += _phi(q[unsafe_offset = row + i]) * S[unsafe_offset = i * hs_i + j]
            d_inv_denom += dout[unsafe_offset = row + j] * num_j

        var d_denom = -d_inv_denom * inv_denom * inv_denom

        # Gradients wrt phi(q_t), S, Z at step t
        for i in range(hs_i):
            var pq_i = _phi(q[unsafe_offset = row + i])
            var d_pq_i = d_denom * Z[unsafe_offset=i]
            dZ[unsafe_offset=i] += d_denom * pq_i
            for j in range(hs_i):
                var d_num_j = dout[unsafe_offset = row + j] * inv_denom
                d_pq_i += d_num_j * S[unsafe_offset = i * hs_i + j]
                dS[unsafe_offset = i * hs_i + j] += d_num_j * pq_i
            dq[unsafe_offset = row + i] = d_pq_i * _dphi(q[unsafe_offset = row + i])

        # Gradients wrt k_t, v_t from dS, dZ
        for j in range(hs_i):
            var dv_j = Float32(0.0)
            for i in range(hs_i):
                dv_j += dS[unsafe_offset = i * hs_i + j] * _phi(k[unsafe_offset = row + i])
            dv[unsafe_offset = row + j] = dv_j

        for i in range(hs_i):
            var d_pk_i = dZ[unsafe_offset=i]
            for j in range(hs_i):
                d_pk_i += dS[unsafe_offset = i * hs_i + j] * v[unsafe_offset = row + j]
            dk[unsafe_offset = row + i] = d_pk_i * _dphi(k[unsafe_offset = row + i])

        # Unwind S, Z back to t-1
        for i in range(hs_i):
            var pk = _phi(k[unsafe_offset = row + i])
            Z[unsafe_offset=i] -= pk
            for j in range(hs_i):
                S[unsafe_offset = i * hs_i + j] -= pk * v[unsafe_offset = row + j]


def linear_attention_fwd(
    ctx: DeviceContext,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    mut out: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    hs: Int,
) raises:
    """Causal Linear Attention forward pass (`hs <= 64`)."""
    if hs > 64:
        raise Error("linear_attention_fwd: hs must be <= 64")
    var bh = B * n_head
    ctx.enqueue_function[_linear_attn_fwd_kernel](
        q.device_buffer,
        k.device_buffer,
        v.device_buffer,
        out.device_buffer,
        Int32(bh),
        Int32(T),
        Int32(hs),
        grid_dim=ceildiv(bh, 64),
        block_dim=64,
    )


def linear_attention_bwd(
    ctx: DeviceContext,
    dout: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    mut dq: GpuTensor,
    mut dk: GpuTensor,
    mut dv: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    hs: Int,
) raises:
    """Causal Linear Attention backward pass (`hs <= 64`)."""
    if hs > 64:
        raise Error("linear_attention_bwd: hs must be <= 64")
    var bh = B * n_head
    ctx.enqueue_function[_linear_attn_bwd_kernel](
        dout.device_buffer,
        q.device_buffer,
        k.device_buffer,
        v.device_buffer,
        dq.device_buffer,
        dk.device_buffer,
        dv.device_buffer,
        Int32(bh),
        Int32(T),
        Int32(hs),
        grid_dim=ceildiv(bh, 64),
        block_dim=64,
    )


# ---------------------------------------------------------------------------
# 5. Multi-Head Latent Attention (MLA, DeepSeek-V2 2024, arXiv:2405.04434)
# ---------------------------------------------------------------------------


def mla_fwd(
    ctx: DeviceContext,
    x: GpuTensor,
    w_q: GpuTensor,
    w_dkv: GpuTensor,
    w_uk: GpuTensor,
    w_uv: GpuTensor,
    mut out: GpuTensor,
    mut c_kv: GpuTensor,
    mut probs: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    C: Int,
    d_c: Int,
    scale: Float32,
) raises:
    """MLA forward: low-rank KV compression `c_kv = x @ w_dkv^T` -> up-project K,V -> causal attention."""
    var BT = B * T
    var hs = C // n_head
    var q_flat = GpuTensor.zeros(ctx, BT, C)
    var k_flat = GpuTensor.zeros(ctx, BT, C)
    var v_flat = GpuTensor.zeros(ctx, BT, C)

    matmul_nt(ctx, x, w_q, q_flat, BT, C, C)
    matmul_nt(ctx, x, w_dkv, c_kv, BT, d_c, C)
    matmul_nt(ctx, c_kv, w_uk, k_flat, BT, C, d_c)
    matmul_nt(ctx, c_kv, w_uv, v_flat, BT, C, d_c)

    var q = GpuTensor.zeros(ctx, B * n_head, T, hs)
    var k = GpuTensor.zeros(ctx, B * n_head, T, hs)
    var v = GpuTensor.zeros(ctx, B * n_head, T, hs)
    ctx.enqueue_function[_heads_split_kernel](
        q_flat.device_buffer, q.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )
    ctx.enqueue_function[_heads_split_kernel](
        k_flat.device_buffer, k.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )
    ctx.enqueue_function[_heads_split_kernel](
        v_flat.device_buffer, v.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )

    var scores = GpuTensor.zeros(ctx, B * n_head, T, T)
    matmul_nt(ctx, q, k, scores, T, T, hs, B * n_head)
    causal_softmax_fwd(ctx, scores, probs, B, n_head, T, scale)

    var out_heads = GpuTensor.zeros(ctx, B * n_head, T, hs)
    matmul_nn(ctx, probs, v, out_heads, T, hs, T, B * n_head)
    ctx.enqueue_function[_heads_merge_kernel](
        out_heads.device_buffer, out.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )


def mla_bwd(
    ctx: DeviceContext,
    dout: GpuTensor,
    x: GpuTensor,
    w_q: GpuTensor,
    w_dkv: GpuTensor,
    w_uk: GpuTensor,
    w_uv: GpuTensor,
    c_kv: GpuTensor,
    probs: GpuTensor,
    mut dx: GpuTensor,
    mut dw_q: GpuTensor,
    mut dw_dkv: GpuTensor,
    mut dw_uk: GpuTensor,
    mut dw_uv: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    C: Int,
    d_c: Int,
    scale: Float32,
) raises:
    """MLA backward pass through causal attention and low-rank KV projections."""
    var BT = B * T
    var hs = C // n_head

    # Recompute Q, K, V from x and c_kv for clean backward
    var q_flat = GpuTensor.zeros(ctx, BT, C)
    var k_flat = GpuTensor.zeros(ctx, BT, C)
    var v_flat = GpuTensor.zeros(ctx, BT, C)
    matmul_nt(ctx, x, w_q, q_flat, BT, C, C)
    matmul_nt(ctx, c_kv, w_uk, k_flat, BT, C, d_c)
    matmul_nt(ctx, c_kv, w_uv, v_flat, BT, C, d_c)

    var q = GpuTensor.zeros(ctx, B * n_head, T, hs)
    var k = GpuTensor.zeros(ctx, B * n_head, T, hs)
    var v = GpuTensor.zeros(ctx, B * n_head, T, hs)
    var dout_h = GpuTensor.zeros(ctx, B * n_head, T, hs)
    ctx.enqueue_function[_heads_split_kernel](
        q_flat.device_buffer, q.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )
    ctx.enqueue_function[_heads_split_kernel](
        k_flat.device_buffer, k.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )
    ctx.enqueue_function[_heads_split_kernel](
        v_flat.device_buffer, v.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )
    ctx.enqueue_function[_heads_split_kernel](
        dout.device_buffer, dout_h.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )

    var dprobs = GpuTensor.zeros(ctx, B * n_head, T, T)
    var dscores = GpuTensor.zeros(ctx, B * n_head, T, T)
    var dq = GpuTensor.zeros(ctx, B * n_head, T, hs)
    var dk = GpuTensor.zeros(ctx, B * n_head, T, hs)
    var dv = GpuTensor.zeros(ctx, B * n_head, T, hs)

    matmul_nt(ctx, dout_h, v, dprobs, T, T, hs, B * n_head)
    matmul_tn(ctx, probs, dout_h, dv, T, hs, T, B * n_head, False)
    causal_softmax_bwd(ctx, dprobs, probs, dscores, B, n_head, T, scale)
    matmul_nn(ctx, dscores, k, dq, T, hs, T, B * n_head)
    matmul_tn(ctx, dscores, q, dk, T, hs, T, B * n_head, False)

    var dq_flat = GpuTensor.zeros(ctx, BT, C)
    var dk_flat = GpuTensor.zeros(ctx, BT, C)
    var dv_flat = GpuTensor.zeros(ctx, BT, C)
    ctx.enqueue_function[_heads_merge_kernel](
        dq.device_buffer, dq_flat.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )
    ctx.enqueue_function[_heads_merge_kernel](
        dk.device_buffer, dk_flat.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )
    ctx.enqueue_function[_heads_merge_kernel](
        dv.device_buffer, dv_flat.device_buffer, Int32(B), Int32(T), Int32(n_head), Int32(hs),
        grid_dim=ceildiv(BT * C, AV_BLOCK), block_dim=AV_BLOCK,
    )

    var dc_kv = GpuTensor.zeros(ctx, BT, d_c)
    var dc_kv_v = GpuTensor.zeros(ctx, BT, d_c)
    matmul_nn(ctx, dk_flat, w_uk, dc_kv, BT, d_c, C)
    matmul_nn(ctx, dv_flat, w_uv, dc_kv_v, BT, d_c, C)
    add_inplace(ctx, dc_kv, dc_kv_v)

    matmul_tn(ctx, dk_flat, c_kv, dw_uk, C, d_c, BT, 1, True)
    matmul_tn(ctx, dv_flat, c_kv, dw_uv, C, d_c, BT, 1, True)

    var dx_kv = GpuTensor.zeros(ctx, BT, C)
    matmul_nn(ctx, dq_flat, w_q, dx, BT, C, C)
    matmul_nn(ctx, dc_kv, w_dkv, dx_kv, BT, C, d_c)
    add_inplace(ctx, dx, dx_kv)

    matmul_tn(ctx, dq_flat, x, dw_q, C, C, BT, 1, True)
    matmul_tn(ctx, dc_kv, x, dw_dkv, d_c, C, BT, 1, True)
