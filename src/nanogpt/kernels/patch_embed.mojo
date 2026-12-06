"""Patchification, [CLS] token prepend/pooling, and positional embedding kernels for ViT."""

from std.math import ceildiv
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from nanogpt.tensor import GpuTensor

comptime PE_BLOCK = 256


def _patchify_fwd_kernel(
    imgs: Pointer[Float32, ImmutAnyOrigin],
    patches: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    H: Int32,
    P: Int32,
    CH: Int32,
):
    """Rearrange `[B, H, H, CH]` images into `[B * (H/P)^2, P * P * CH]` patches."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var h_i = Int(H)
    var p_i = Int(P)
    var ch_i = Int(CH)
    var total = b_i * h_i * h_i * ch_i
    if gid < total:
        var c = gid % ch_i
        var tmp = gid // ch_i
        var x = tmp % h_i
        tmp //= h_i
        var y = tmp % h_i
        var b = tmp // h_i

        var grid = h_i // p_i
        var py = y // p_i
        var px = x // p_i
        var dy = y % p_i
        var dx = x % p_i

        var patch_idx = b * (grid * grid) + py * grid + px
        var patch_dim = p_i * p_i * ch_i
        var in_patch = (dy * p_i + dx) * ch_i + c
        patches[unsafe_offset = patch_idx * patch_dim + in_patch] = imgs[unsafe_offset=gid]


def _patchify_bwd_kernel(
    dpatches: Pointer[Float32, ImmutAnyOrigin],
    dimgs: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    H: Int32,
    P: Int32,
    CH: Int32,
):
    """Inverse of `_patchify_fwd_kernel`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var h_i = Int(H)
    var p_i = Int(P)
    var ch_i = Int(CH)
    var total = b_i * h_i * h_i * ch_i
    if gid < total:
        var c = gid % ch_i
        var tmp = gid // ch_i
        var x = tmp % h_i
        tmp //= h_i
        var y = tmp % h_i
        var b = tmp // h_i

        var grid = h_i // p_i
        var py = y // p_i
        var px = x // p_i
        var dy = y % p_i
        var dx = x % p_i

        var patch_idx = b * (grid * grid) + py * grid + px
        var patch_dim = p_i * p_i * ch_i
        var in_patch = (dy * p_i + dx) * ch_i + c
        dimgs[unsafe_offset=gid] = dpatches[unsafe_offset = patch_idx * patch_dim + in_patch]


def _cls_pos_add_fwd_kernel(
    proj: Pointer[Float32, ImmutAnyOrigin],
    cls_tok: Pointer[Float32, ImmutAnyOrigin],
    pos_emb: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
):
    """Prepend `cls_tok[C]` and add `pos_emb[N+1, C]` -> `out[B, N+1, C]`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var n_i = Int(N)
    var s_i = n_i + 1
    var c_i = Int(C)
    var total = b_i * s_i * c_i
    if gid < total:
        var c = gid % c_i
        var bs = gid // c_i
        var s = bs % s_i
        var b = bs // s_i

        var base_val: Float32
        if s == 0:
            base_val = cls_tok[unsafe_offset=c]
        else:
            base_val = proj[unsafe_offset = (b * n_i + (s - 1)) * c_i + c]
        out_ptr[unsafe_offset=gid] = base_val + pos_emb[unsafe_offset = s * c_i + c]


def _cls_pos_add_bwd_proj_kernel(
    dseq: Pointer[Float32, ImmutAnyOrigin],
    dproj: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
):
    """Extract patch gradients `dseq[:, 1:, :]` -> `dproj[B*N, C]`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var n_i = Int(N)
    var c_i = Int(C)
    var total = b_i * n_i * c_i
    if gid < total:
        var c = gid % c_i
        var bn = gid // c_i
        var p = bn % n_i
        var b = bn // n_i
        var s_i = n_i + 1
        dproj[unsafe_offset=gid] = dseq[unsafe_offset = (b * s_i + (p + 1)) * c_i + c]


def _cls_pos_add_bwd_params_kernel(
    dseq: Pointer[Float32, ImmutAnyOrigin],
    dcls: Pointer[Float32, MutAnyOrigin],
    dpos: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    S: Int32,
    C: Int32,
):
    """Accumulate `dcls[c] += sum_b dseq[b, 0, c]` and `dpos[s, c] += sum_b dseq[b, s, c]`."""
    var sc = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var s_i = Int(S)
    var c_i = Int(C)
    if sc < s_i * c_i:
        var c = sc % c_i
        var s = sc // c_i
        var acc: Float32 = 0.0
        for b in range(b_i):
            acc += dseq[unsafe_offset = (b * s_i + s) * c_i + c]
        dpos[unsafe_offset=sc] = dpos[unsafe_offset=sc] + acc
        if s == 0:
            dcls[unsafe_offset=c] = dcls[unsafe_offset=c] + acc


def _cls_pool_fwd_kernel(
    seq: Pointer[Float32, ImmutAnyOrigin],
    pooled: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    S: Int32,
    C: Int32,
):
    """Extract `[CLS]` token `seq[:, 0, :]` -> `pooled[B, C]`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var s_i = Int(S)
    var c_i = Int(C)
    if gid < b_i * c_i:
        var c = gid % c_i
        var b = gid // c_i
        pooled[unsafe_offset=gid] = seq[unsafe_offset = (b * s_i) * c_i + c]


def _cls_pool_bwd_kernel(
    dpooled: Pointer[Float32, ImmutAnyOrigin],
    dseq: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    S: Int32,
    C: Int32,
):
    """Scatter `dpooled[B, C]` into position 0 of `dseq[B, S, C]` (zeros elsewhere)."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var s_i = Int(S)
    var c_i = Int(C)
    if gid < b_i * s_i * c_i:
        var c = gid % c_i
        var bs = gid // c_i
        var s = bs % s_i
        var b = bs // s_i
        if s == 0:
            dseq[unsafe_offset=gid] = dpooled[unsafe_offset = b * c_i + c]
        else:
            dseq[unsafe_offset=gid] = 0.0


def patchify_fwd(
    ctx: DeviceContext, imgs: GpuTensor, mut patches: GpuTensor, B: Int, H: Int, P: Int, CH: Int
) raises:
    var total = B * H * H * CH
    ctx.enqueue_function[_patchify_fwd_kernel](
        imgs.device_buffer,
        patches.device_buffer,
        Int32(B),
        Int32(H),
        Int32(P),
        Int32(CH),
        grid_dim=ceildiv(total, PE_BLOCK),
        block_dim=PE_BLOCK,
    )


def patchify_bwd(
    ctx: DeviceContext, dpatches: GpuTensor, mut dimgs: GpuTensor, B: Int, H: Int, P: Int, CH: Int
) raises:
    var total = B * H * H * CH
    ctx.enqueue_function[_patchify_bwd_kernel](
        dpatches.device_buffer,
        dimgs.device_buffer,
        Int32(B),
        Int32(H),
        Int32(P),
        Int32(CH),
        grid_dim=ceildiv(total, PE_BLOCK),
        block_dim=PE_BLOCK,
    )


def cls_pos_add_fwd(
    ctx: DeviceContext,
    proj: GpuTensor,
    cls_tok: GpuTensor,
    pos_emb: GpuTensor,
    mut out: GpuTensor,
    B: Int,
    N: Int,
    C: Int,
) raises:
    var total = B * (N + 1) * C
    ctx.enqueue_function[_cls_pos_add_fwd_kernel](
        proj.device_buffer,
        cls_tok.device_buffer,
        pos_emb.device_buffer,
        out.device_buffer,
        Int32(B),
        Int32(N),
        Int32(C),
        grid_dim=ceildiv(total, PE_BLOCK),
        block_dim=PE_BLOCK,
    )


def cls_pos_add_bwd(
    ctx: DeviceContext,
    dseq: GpuTensor,
    mut dproj: GpuTensor,
    mut dcls: GpuTensor,
    mut dpos: GpuTensor,
    B: Int,
    N: Int,
    C: Int,
) raises:
    var S = N + 1
    ctx.enqueue_function[_cls_pos_add_bwd_proj_kernel](
        dseq.device_buffer,
        dproj.device_buffer,
        Int32(B),
        Int32(N),
        Int32(C),
        grid_dim=ceildiv(B * N * C, PE_BLOCK),
        block_dim=PE_BLOCK,
    )
    ctx.enqueue_function[_cls_pos_add_bwd_params_kernel](
        dseq.device_buffer,
        dcls.device_buffer,
        dpos.device_buffer,
        Int32(B),
        Int32(S),
        Int32(C),
        grid_dim=ceildiv(S * C, PE_BLOCK),
        block_dim=PE_BLOCK,
    )


def cls_pool_fwd(
    ctx: DeviceContext, seq: GpuTensor, mut pooled: GpuTensor, B: Int, S: Int, C: Int
) raises:
    ctx.enqueue_function[_cls_pool_fwd_kernel](
        seq.device_buffer,
        pooled.device_buffer,
        Int32(B),
        Int32(S),
        Int32(C),
        grid_dim=ceildiv(B * C, PE_BLOCK),
        block_dim=PE_BLOCK,
    )


def cls_pool_bwd(
    ctx: DeviceContext, dpooled: GpuTensor, mut dseq: GpuTensor, B: Int, S: Int, C: Int
) raises:
    ctx.enqueue_function[_cls_pool_bwd_kernel](
        dpooled.device_buffer,
        dseq.device_buffer,
        Int32(B),
        Int32(S),
        Int32(C),
        grid_dim=ceildiv(B * S * C, PE_BLOCK),
        block_dim=PE_BLOCK,
    )
