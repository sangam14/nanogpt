"""GPT-2 / nanoGPT Transformer model with explicit Metal GPU forward & backward passes."""

from std.math import ceildiv, cos, exp, log, sin, sqrt
from std.memory import stack_allocation
from max.gpu import block_idx, block_dim, thread_idx, barrier
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.config import GPTConfig
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn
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
from nanogpt.kernels.layernorm import layernorm_fwd, layernorm_bwd
from nanogpt.kernels.attention import (
    causal_softmax_fwd,
    causal_softmax_bwd,
    doc_causal_softmax_fwd,
    doc_causal_softmax_bwd,
)
from nanogpt.kernels.rope import rope_fwd, rope_bwd
from nanogpt.kernels.embedding import embedding_fwd, embedding_bwd
from nanogpt.kernels.loss import cross_entropy_fwd_bwd_inplace

comptime MODEL_BLOCK = 256


def _qkv_split_kernel(
    qkv: Pointer[Float32, ImmutAnyOrigin],
    q: Pointer[Float32, MutAnyOrigin],
    k: Pointer[Float32, MutAnyOrigin],
    v: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    n_head: Int32,
    hs: Int32,
):
    """Unpack `[B, T, 3*C]` into `q, k, v` each of shape `[B*n_head, T, hs]`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var t_i = Int(T)
    var h_i = Int(n_head)
    var hs_i = Int(hs)
    var c_i = h_i * hs_i
    var total = b_i * t_i * c_i
    if gid < total:
        var d = gid % hs_i
        var tmp = gid // hs_i
        var h = tmp % h_i
        tmp //= h_i
        var t = tmp % t_i
        var b = tmp // t_i

        var src_base = (b * t_i + t) * (3 * c_i) + h * hs_i + d
        var dst_idx = ((b * h_i + h) * t_i + t) * hs_i + d
        q[unsafe_offset=dst_idx] = qkv[unsafe_offset=src_base]
        k[unsafe_offset=dst_idx] = qkv[unsafe_offset = src_base + c_i]
        v[unsafe_offset=dst_idx] = qkv[unsafe_offset = src_base + 2 * c_i]


def _qkv_merge_grad_kernel(
    dq: Pointer[Float32, ImmutAnyOrigin],
    dk: Pointer[Float32, ImmutAnyOrigin],
    dv: Pointer[Float32, ImmutAnyOrigin],
    dqkv: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    n_head: Int32,
    hs: Int32,
):
    """Pack `dq, dk, dv` (`[B*n_head, T, hs]`) back into `dqkv` (`[B, T, 3*C]`)."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var t_i = Int(T)
    var h_i = Int(n_head)
    var hs_i = Int(hs)
    var c_i = h_i * hs_i
    var total = b_i * t_i * c_i
    if gid < total:
        var d = gid % hs_i
        var tmp = gid // hs_i
        var h = tmp % h_i
        tmp //= h_i
        var t = tmp % t_i
        var b = tmp // t_i

        var src_idx = ((b * h_i + h) * t_i + t) * hs_i + d
        var dst_base = (b * t_i + t) * (3 * c_i) + h * hs_i + d
        dqkv[unsafe_offset=dst_base] = dq[unsafe_offset=src_idx]
        dqkv[unsafe_offset = dst_base + c_i] = dk[unsafe_offset=src_idx]
        dqkv[unsafe_offset = dst_base + 2 * c_i] = dv[unsafe_offset=src_idx]


def _heads_merge_kernel(
    src: Pointer[Float32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    n_head: Int32,
    hs: Int32,
):
    """Transpose `[B, n_head, T, hs]` -> `[B, T, C]`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var t_i = Int(T)
    var h_i = Int(n_head)
    var hs_i = Int(hs)
    var c_i = h_i * hs_i
    var total = b_i * t_i * c_i
    if gid < total:
        var d = gid % hs_i
        var tmp = gid // hs_i
        var h = tmp % h_i
        tmp //= h_i
        var t = tmp % t_i
        var b = tmp // t_i
        var src_idx = ((b * h_i + h) * t_i + t) * hs_i + d
        var dst_idx = (b * t_i + t) * c_i + h * hs_i + d
        dst[unsafe_offset=dst_idx] = src[unsafe_offset=src_idx]


def _heads_split_kernel(
    src: Pointer[Float32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    n_head: Int32,
    hs: Int32,
):
    """Transpose `[B, T, C]` -> `[B, n_head, T, hs]`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var t_i = Int(T)
    var h_i = Int(n_head)
    var hs_i = Int(hs)
    var c_i = h_i * hs_i
    var total = b_i * t_i * c_i
    if gid < total:
        var d = gid % hs_i
        var tmp = gid // hs_i
        var h = tmp % h_i
        tmp //= h_i
        var t = tmp % t_i
        var b = tmp // t_i
        var src_idx = (b * t_i + t) * c_i + h * hs_i + d
        var dst_idx = ((b * h_i + h) * t_i + t) * hs_i + d
        dst[unsafe_offset=dst_idx] = src[unsafe_offset=src_idx]


def _single_embed_kernel[
    use_wpe: Bool
](
    wte: Pointer[Float32, ImmutAnyOrigin],
    wpe: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    token_id: Int32,
    pos: Int32,
    C: Int32,
):
    var c = Int(block_idx.x * block_dim.x + thread_idx.x)
    var c_i = Int(C)
    if c < c_i:
        var val = wte[unsafe_offset = Int(token_id) * c_i + c]
        comptime if use_wpe:
            val += wpe[unsafe_offset = Int(pos) * c_i + c]
        out_ptr[unsafe_offset=c] = val


def _kv_cache_append_kernel(
    k_in: Pointer[Float32, ImmutAnyOrigin],
    v_in: Pointer[Float32, ImmutAnyOrigin],
    k_cache: Pointer[Float32, MutAnyOrigin],
    v_cache: Pointer[Float32, MutAnyOrigin],
    pos: Int32,
    block_size: Int32,
    n_head: Int32,
    hs: Int32,
):
    """Append single-step `k_in, v_in [n_head, hs]` into `[n_head, block_size, hs]` at `pos`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var h_i = Int(n_head)
    var hs_i = Int(hs)
    var bs_i = Int(block_size)
    if gid < h_i * hs_i:
        var d = gid % hs_i
        var h = gid // hs_i
        var dst = (h * bs_i + Int(pos)) * hs_i + d
        k_cache[unsafe_offset=dst] = k_in[unsafe_offset=gid]
        v_cache[unsafe_offset=dst] = v_in[unsafe_offset=gid]


def _kv_cache_attn_kernel(
    q: Pointer[Float32, ImmutAnyOrigin],
    k_cache: Pointer[Float32, ImmutAnyOrigin],
    v_cache: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    pos: Int32,
    block_size: Int32,
    hs: Int32,
    scale: Float32,
):
    """One threadgroup (128 threads) per head `h` computing attention over `0..pos`."""
    comptime KV_BLOCK = 128
    var sdata = stack_allocation[
        KV_BLOCK, Float32, address_space = AddressSpace.SHARED
    ]()
    var h = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var hs_i = Int(hs)
    var bs_i = Int(block_size)
    var seq_n = Int(pos) + 1
    var q_base = h * hs_i
    var kv_base = h * bs_i * hs_i

    # 1. Compute max score over t in 0..pos
    var local_max = Float32(-1e30)
    var t = tid
    while t < seq_n:
        var dot = Float32(0.0)
        for d in range(hs_i):
            dot += q[unsafe_offset = q_base + d] * k_cache[unsafe_offset = kv_base + t * hs_i + d]
        var sc = dot * scale
        if sc > local_max:
            local_max = sc
        t += KV_BLOCK
    sdata[unsafe_offset=tid] = local_max
    barrier()

    var stride = KV_BLOCK // 2
    while stride > 0:
        if tid < stride:
            var other = sdata[unsafe_offset = tid + stride]
            if other > sdata[unsafe_offset=tid]:
                sdata[unsafe_offset=tid] = other
        barrier()
        stride //= 2
    var row_max = sdata[unsafe_offset=0]
    barrier()

    # 2. Compute sum of exp(score - row_max)
    var local_sum = Float32(0.0)
    t = tid
    while t < seq_n:
        var dot = Float32(0.0)
        for d in range(hs_i):
            dot += q[unsafe_offset = q_base + d] * k_cache[unsafe_offset = kv_base + t * hs_i + d]
        local_sum += exp(dot * scale - row_max)
        t += KV_BLOCK
    sdata[unsafe_offset=tid] = local_sum
    barrier()

    stride = KV_BLOCK // 2
    while stride > 0:
        if tid < stride:
            sdata[unsafe_offset=tid] = sdata[unsafe_offset=tid] + sdata[unsafe_offset = tid + stride]
        barrier()
        stride //= 2
    var inv_sum = Float32(1.0) / sdata[unsafe_offset=0]
    barrier()

    # 3. Weighted sum of V across t in 0..pos for each d in 0..hs
    var d_idx = tid
    while d_idx < hs_i:
        var acc = Float32(0.0)
        for ti in range(seq_n):
            var dot = Float32(0.0)
            for dd in range(hs_i):
                dot += q[unsafe_offset = q_base + dd] * k_cache[unsafe_offset = kv_base + ti * hs_i + dd]
            var w = exp(dot * scale - row_max) * inv_sum
            acc += w * v_cache[unsafe_offset = kv_base + ti * hs_i + d_idx]
        out_ptr[unsafe_offset = q_base + d_idx] = acc
        d_idx += KV_BLOCK


struct KVCache(Movable):
    """Per-layer Key/Value cache on Metal GPU for O(T) incremental decoding."""

    var k_layers: List[GpuTensor]
    var v_layers: List[GpuTensor]
    var block_size: Int
    var cur_len: Int

    def __init__(
        out self,
        var k_layers: List[GpuTensor],
        var v_layers: List[GpuTensor],
        block_size: Int,
    ):
        self.k_layers = k_layers^
        self.v_layers = v_layers^
        self.block_size = block_size
        self.cur_len = 0

    @staticmethod
    def create(ctx: DeviceContext, cfg: GPTConfig) raises -> KVCache:
        var ks = List[GpuTensor]()
        var vs = List[GpuTensor]()
        var hs = cfg.n_embd // cfg.n_head
        for _ in range(cfg.n_layer):
            ks.append(GpuTensor.zeros(ctx, cfg.n_head, cfg.block_size, hs))
            vs.append(GpuTensor.zeros(ctx, cfg.n_head, cfg.block_size, hs))
        return KVCache(ks^, vs^, cfg.block_size)

    def reset(mut self):
        self.cur_len = 0


def _lcg_next(mut state: UInt64) -> UInt64:
    state = state * 6364136223846793005 + 1442695040888963407
    return state


def _normal_sample(mut state: UInt64, std: Float32) -> Float32:
    """Box-Muller normal sample with standard deviation `std`."""
    var u1 = Float32((_lcg_next(state) >> 11) & 0x1FFFFF) / Float32(2097152.0)
    var u2 = Float32((_lcg_next(state) >> 11) & 0x1FFFFF) / Float32(2097152.0)
    if u1 < 1e-6:
        u1 = 1e-6
    var r = sqrt(Float32(-2.0) * log(u1))
    var theta = Float32(6.283185307179586) * u2
    return r * cos(theta) * std


def _init_normal_tensor(
    ctx: DeviceContext, mut t: GpuTensor, std: Float32, mut seed: UInt64
) raises:
    var n = t.numel()
    var h = List[Float32](capacity=n)
    for _ in range(n):
        h.append(_normal_sample(seed, std))
    var tmp = GpuTensor.from_host(ctx, h, t.d0, t.d1, t.d2, t.d3)
    ctx.enqueue_copy(t.device_buffer, tmp.device_buffer)
    ctx.synchronize()


def _init_ones_tensor(ctx: DeviceContext, mut t: GpuTensor) raises:
    var n = t.numel()
    var h = List[Float32](capacity=n)
    for _ in range(n):
        h.append(1.0)
    var tmp = GpuTensor.from_host(ctx, h, t.d0, t.d1, t.d2, t.d3)
    ctx.enqueue_copy(t.device_buffer, tmp.device_buffer)
    ctx.synchronize()


struct BlockTensors(Movable):
    """Parameters or parameter gradients for one Transformer block."""

    var ln1_w: GpuTensor
    var ln1_b: GpuTensor
    var c_attn_w: GpuTensor
    var c_attn_b: GpuTensor
    var c_proj_w: GpuTensor
    var c_proj_b: GpuTensor
    var ln2_w: GpuTensor
    var ln2_b: GpuTensor
    var mlp_fc_w: GpuTensor
    var mlp_fc_b: GpuTensor
    var mlp_proj_w: GpuTensor
    var mlp_proj_b: GpuTensor

    def __init__(
        out self,
        var ln1_w: GpuTensor,
        var ln1_b: GpuTensor,
        var c_attn_w: GpuTensor,
        var c_attn_b: GpuTensor,
        var c_proj_w: GpuTensor,
        var c_proj_b: GpuTensor,
        var ln2_w: GpuTensor,
        var ln2_b: GpuTensor,
        var mlp_fc_w: GpuTensor,
        var mlp_fc_b: GpuTensor,
        var mlp_proj_w: GpuTensor,
        var mlp_proj_b: GpuTensor,
    ):
        self.ln1_w = ln1_w^
        self.ln1_b = ln1_b^
        self.c_attn_w = c_attn_w^
        self.c_attn_b = c_attn_b^
        self.c_proj_w = c_proj_w^
        self.c_proj_b = c_proj_b^
        self.ln2_w = ln2_w^
        self.ln2_b = ln2_b^
        self.mlp_fc_w = mlp_fc_w^
        self.mlp_fc_b = mlp_fc_b^
        self.mlp_proj_w = mlp_proj_w^
        self.mlp_proj_b = mlp_proj_b^

    @staticmethod
    def zeros(ctx: DeviceContext, cfg: GPTConfig) raises -> BlockTensors:
        var C = cfg.n_embd
        return BlockTensors(
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, 3 * C, C),
            GpuTensor.zeros(ctx, 3 * C),
            GpuTensor.zeros(ctx, C, C),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, 4 * C, C),
            GpuTensor.zeros(ctx, 4 * C),
            GpuTensor.zeros(ctx, C, 4 * C),
            GpuTensor.zeros(ctx, C),
        )


struct GPTParameters(Movable):
    """All trainable weights (or gradients) of a GPT model."""

    var wte: GpuTensor
    var wpe: GpuTensor
    var blocks: List[BlockTensors]
    var ln_f_w: GpuTensor
    var ln_f_b: GpuTensor

    def __init__(
        out self,
        var wte: GpuTensor,
        var wpe: GpuTensor,
        var blocks: List[BlockTensors],
        var ln_f_w: GpuTensor,
        var ln_f_b: GpuTensor,
    ):
        self.wte = wte^
        self.wpe = wpe^
        self.blocks = blocks^
        self.ln_f_w = ln_f_w^
        self.ln_f_b = ln_f_b^

    @staticmethod
    def zeros(ctx: DeviceContext, cfg: GPTConfig) raises -> GPTParameters:
        var blocks = List[BlockTensors]()
        for _ in range(cfg.n_layer):
            blocks.append(BlockTensors.zeros(ctx, cfg))
        return GPTParameters(
            GpuTensor.zeros(ctx, cfg.vocab_size, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.block_size, cfg.n_embd),
            blocks^,
            GpuTensor.zeros(ctx, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.n_embd),
        )


struct AdamWState(Movable):
    """First and second moment buffers (`m`, `v`) matching `GPTParameters`."""

    var m: GPTParameters
    var v: GPTParameters

    def __init__(out self, var m: GPTParameters, var v: GPTParameters):
        self.m = m^
        self.v = v^

    @staticmethod
    def create(ctx: DeviceContext, cfg: GPTConfig) raises -> AdamWState:
        return AdamWState(
            GPTParameters.zeros(ctx, cfg), GPTParameters.zeros(ctx, cfg)
        )


struct BlockActivations(Movable):
    """Cached forward-pass intermediates for one Transformer block.

    Only tensors needed later in `backward()` are stored per layer; transient
    intermediates (`qkv`, `att_scores`, `att_out_heads`, `proj_out`, `mlp_proj`)
    live as single shared scratch buffers on `GPT`.
    """

    var ln1_out: GpuTensor
    var ln1_mean: GpuTensor
    var ln1_rstd: GpuTensor
    var q: GpuTensor
    var k: GpuTensor
    var v: GpuTensor
    var att_probs: GpuTensor
    var att_probs_drop: GpuTensor
    var att_drop_mask: GpuTensor
    var att_out: GpuTensor
    var proj_drop_mask: GpuTensor
    var res1: GpuTensor
    var ln2_out: GpuTensor
    var ln2_mean: GpuTensor
    var ln2_rstd: GpuTensor
    var mlp_fc: GpuTensor
    var mlp_gelu: GpuTensor
    var mlp_drop_mask: GpuTensor
    var res2: GpuTensor

    def __init__(
        out self,
        var ln1_out: GpuTensor,
        var ln1_mean: GpuTensor,
        var ln1_rstd: GpuTensor,
        var q: GpuTensor,
        var k: GpuTensor,
        var v: GpuTensor,
        var att_probs: GpuTensor,
        var att_probs_drop: GpuTensor,
        var att_drop_mask: GpuTensor,
        var att_out: GpuTensor,
        var proj_drop_mask: GpuTensor,
        var res1: GpuTensor,
        var ln2_out: GpuTensor,
        var ln2_mean: GpuTensor,
        var ln2_rstd: GpuTensor,
        var mlp_fc: GpuTensor,
        var mlp_gelu: GpuTensor,
        var mlp_drop_mask: GpuTensor,
        var res2: GpuTensor,
    ):
        self.ln1_out = ln1_out^
        self.ln1_mean = ln1_mean^
        self.ln1_rstd = ln1_rstd^
        self.q = q^
        self.k = k^
        self.v = v^
        self.att_probs = att_probs^
        self.att_probs_drop = att_probs_drop^
        self.att_drop_mask = att_drop_mask^
        self.att_out = att_out^
        self.proj_drop_mask = proj_drop_mask^
        self.res1 = res1^
        self.ln2_out = ln2_out^
        self.ln2_mean = ln2_mean^
        self.ln2_rstd = ln2_rstd^
        self.mlp_fc = mlp_fc^
        self.mlp_gelu = mlp_gelu^
        self.mlp_drop_mask = mlp_drop_mask^
        self.res2 = res2^

    @staticmethod
    def zeros(ctx: DeviceContext, B: Int, T: Int, cfg: GPTConfig) raises -> BlockActivations:
        var BT = B * T
        var C = cfg.n_embd
        var H = cfg.n_head
        var hs = C // H
        return BlockActivations(
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, B * H, T, hs),
            GpuTensor.zeros(ctx, B * H, T, hs),
            GpuTensor.zeros(ctx, B * H, T, hs),
            GpuTensor.zeros(ctx, B * H, T, T),
            GpuTensor.zeros(ctx, B * H, T, T),
            GpuTensor.zeros(ctx, B * H, T, T),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, BT, 4 * C),
            GpuTensor.zeros(ctx, BT, 4 * C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
        )


def _upload_int32(
    ctx: DeviceContext, vals: List[Int32], mut dst: DeviceBuffer[DType.int32]
) raises:
    var n = len(vals)
    var cap = len(dst)
    var h = ctx.enqueue_create_host_buffer[DType.int32](cap)
    for i in range(n):
        h[i] = vals[i]
    for i in range(n, cap):
        h[i] = 0
    ctx.enqueue_copy(dst, h)
    ctx.synchronize()


struct GPT(Movable):
    """nanoGPT model holding parameters, gradients, and static activation buffers."""

    var config: GPTConfig
    var batch_size: Int
    var max_seq_len: Int
    var cur_seq_len: Int
    var params: GPTParameters
    var grads: GPTParameters
    var idx_gpu: DeviceBuffer[DType.int32]
    var targets_gpu: DeviceBuffer[DType.int32]
    var doc_ids_gpu: DeviceBuffer[DType.int32]
    var use_doc_mask: Bool
    var emb_raw: GpuTensor
    var emb_drop: GpuTensor
    var emb_drop_mask: GpuTensor
    var blocks_act: List[BlockActivations]
    var ln_f_out: GpuTensor
    var ln_f_mean: GpuTensor
    var ln_f_rstd: GpuTensor
    var logits: GpuTensor
    # Scratch buffers reused during forward & backward passes
    var d_res: GpuTensor
    var d_res_tmp: GpuTensor
    var d_ln: GpuTensor
    var d_mlp_fc: GpuTensor
    var d_mlp_gelu: GpuTensor
    var d_qkv: GpuTensor
    var d_q: GpuTensor
    var d_k: GpuTensor
    var d_v: GpuTensor
    var d_att_scores: GpuTensor
    var d_att_probs: GpuTensor
    var d_att_probs_drop: GpuTensor
    var d_att_out_heads: GpuTensor
    var d_att_out: GpuTensor

    def __init__(
        out self,
        config: GPTConfig,
        batch_size: Int,
        max_seq_len: Int,
        var params: GPTParameters,
        var grads: GPTParameters,
        var idx_gpu: DeviceBuffer[DType.int32],
        var targets_gpu: DeviceBuffer[DType.int32],
        var doc_ids_gpu: DeviceBuffer[DType.int32],
        var emb_raw: GpuTensor,
        var emb_drop: GpuTensor,
        var emb_drop_mask: GpuTensor,
        var blocks_act: List[BlockActivations],
        var ln_f_out: GpuTensor,
        var ln_f_mean: GpuTensor,
        var ln_f_rstd: GpuTensor,
        var logits: GpuTensor,
        var d_res: GpuTensor,
        var d_res_tmp: GpuTensor,
        var d_ln: GpuTensor,
        var d_mlp_fc: GpuTensor,
        var d_mlp_gelu: GpuTensor,
        var d_qkv: GpuTensor,
        var d_q: GpuTensor,
        var d_k: GpuTensor,
        var d_v: GpuTensor,
        var d_att_scores: GpuTensor,
        var d_att_probs: GpuTensor,
        var d_att_probs_drop: GpuTensor,
        var d_att_out_heads: GpuTensor,
        var d_att_out: GpuTensor,
    ):
        self.config = config.copy()
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.cur_seq_len = max_seq_len
        self.params = params^
        self.grads = grads^
        self.idx_gpu = idx_gpu^
        self.targets_gpu = targets_gpu^
        self.doc_ids_gpu = doc_ids_gpu^
        self.use_doc_mask = False
        self.emb_raw = emb_raw^
        self.emb_drop = emb_drop^
        self.emb_drop_mask = emb_drop_mask^
        self.blocks_act = blocks_act^
        self.ln_f_out = ln_f_out^
        self.ln_f_mean = ln_f_mean^
        self.ln_f_rstd = ln_f_rstd^
        self.logits = logits^
        self.d_res = d_res^
        self.d_res_tmp = d_res_tmp^
        self.d_ln = d_ln^
        self.d_mlp_fc = d_mlp_fc^
        self.d_mlp_gelu = d_mlp_gelu^
        self.d_qkv = d_qkv^
        self.d_q = d_q^
        self.d_k = d_k^
        self.d_v = d_v^
        self.d_att_scores = d_att_scores^
        self.d_att_probs = d_att_probs^
        self.d_att_probs_drop = d_att_probs_drop^
        self.d_att_out_heads = d_att_out_heads^
        self.d_att_out = d_att_out^

    @staticmethod
    def create(
        ctx: DeviceContext, config: GPTConfig, batch_size: Int, seq_len: Int
    ) raises -> GPT:
        """Allocate all GPU buffers for parameters, gradients, and activations."""
        if (
            batch_size <= 0
            or seq_len <= 0
            or config.block_size <= 0
            or config.vocab_size <= 0
            or config.n_layer <= 0
            or config.n_head <= 0
            or config.n_embd <= 0
        ):
            raise Error("GPT.create: all model/batch dimensions must be > 0")
        if config.n_embd % config.n_head != 0:
            raise Error("GPTConfig: n_embd must be divisible by n_head")
        if seq_len > config.block_size:
            raise Error("GPT.create: seq_len exceeds config.block_size")

        var BT = batch_size * seq_len
        var C = config.n_embd
        var H = config.n_head
        var hs = C // H
        var V = config.vocab_size

        var blocks_act = List[BlockActivations]()
        for _ in range(config.n_layer):
            blocks_act.append(BlockActivations.zeros(ctx, batch_size, seq_len, config))

        return GPT(
            config,
            batch_size,
            seq_len,
            GPTParameters.zeros(ctx, config),
            GPTParameters.zeros(ctx, config),
            ctx.enqueue_create_buffer[DType.int32](BT),
            ctx.enqueue_create_buffer[DType.int32](BT),
            ctx.enqueue_create_buffer[DType.int32](BT),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            blocks_act^,
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, BT, V),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, 4 * C),
            GpuTensor.zeros(ctx, BT, 4 * C),
            GpuTensor.zeros(ctx, BT, 3 * C),
            GpuTensor.zeros(ctx, batch_size * H, seq_len, hs),
            GpuTensor.zeros(ctx, batch_size * H, seq_len, hs),
            GpuTensor.zeros(ctx, batch_size * H, seq_len, hs),
            GpuTensor.zeros(ctx, batch_size * H, seq_len, seq_len),
            GpuTensor.zeros(ctx, batch_size * H, seq_len, seq_len),
            GpuTensor.zeros(ctx, batch_size * H, seq_len, seq_len),
            GpuTensor.zeros(ctx, batch_size * H, seq_len, hs),
            GpuTensor.zeros(ctx, BT, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: UInt64) raises:
        """Initialize weights following GPT-2 / nanoGPT scaling rules."""
        var s = seed
        var base_std = Float32(0.02)
        var proj_std = base_std / sqrt(Float32(2 * self.config.n_layer))
        _init_normal_tensor(ctx, self.params.wte, base_std, s)
        _init_normal_tensor(ctx, self.params.wpe, base_std, s)
        _init_ones_tensor(ctx, self.params.ln_f_w)
        self.params.ln_f_b.zero_(ctx)

        for l in range(self.config.n_layer):
            _init_ones_tensor(ctx, self.params.blocks[l].ln1_w)
            self.params.blocks[l].ln1_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].c_attn_w, base_std, s)
            self.params.blocks[l].c_attn_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].c_proj_w, proj_std, s)
            self.params.blocks[l].c_proj_b.zero_(ctx)
            _init_ones_tensor(ctx, self.params.blocks[l].ln2_w)
            self.params.blocks[l].ln2_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].mlp_fc_w, base_std, s)
            self.params.blocks[l].mlp_fc_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].mlp_proj_w, proj_std, s)
            self.params.blocks[l].mlp_proj_b.zero_(ctx)

    def zero_grad(mut self, ctx: DeviceContext) raises:
        """Zero all parameter gradient buffers on the GPU."""
        self.grads.wte.zero_(ctx)
        self.grads.wpe.zero_(ctx)
        self.grads.ln_f_w.zero_(ctx)
        self.grads.ln_f_b.zero_(ctx)
        for l in range(self.config.n_layer):
            self.grads.blocks[l].ln1_w.zero_(ctx)
            self.grads.blocks[l].ln1_b.zero_(ctx)
            self.grads.blocks[l].c_attn_w.zero_(ctx)
            self.grads.blocks[l].c_attn_b.zero_(ctx)
            self.grads.blocks[l].c_proj_w.zero_(ctx)
            self.grads.blocks[l].c_proj_b.zero_(ctx)
            self.grads.blocks[l].ln2_w.zero_(ctx)
            self.grads.blocks[l].ln2_b.zero_(ctx)
            self.grads.blocks[l].mlp_fc_w.zero_(ctx)
            self.grads.blocks[l].mlp_fc_b.zero_(ctx)
            self.grads.blocks[l].mlp_proj_w.zero_(ctx)
            self.grads.blocks[l].mlp_proj_b.zero_(ctx)

    def num_parameters(self) -> Int:
        """Count unique trainable parameters (wte is tied with lm_head)."""
        var total = self.params.wte.numel() + self.params.wpe.numel() + self.params.ln_f_w.numel()
        if self.config.bias:
            total += self.params.ln_f_b.numel()
        for l in range(self.config.n_layer):
            total += self.params.blocks[l].ln1_w.numel()
            total += self.params.blocks[l].c_attn_w.numel()
            total += self.params.blocks[l].c_proj_w.numel()
            total += self.params.blocks[l].ln2_w.numel()
            total += self.params.blocks[l].mlp_fc_w.numel()
            total += self.params.blocks[l].mlp_proj_w.numel()
            if self.config.bias:
                total += self.params.blocks[l].ln1_b.numel()
                total += self.params.blocks[l].c_attn_b.numel()
                total += self.params.blocks[l].c_proj_b.numel()
                total += self.params.blocks[l].ln2_b.numel()
                total += self.params.blocks[l].mlp_fc_b.numel()
                total += self.params.blocks[l].mlp_proj_b.numel()
        return total

    def forward(
        mut self,
        ctx: DeviceContext,
        idx: List[Int32],
        targets: List[Int32],
        train_mode: Bool,
        seed: UInt64,
        doc_ids: List[Int32] = List[Int32](),
    ) raises -> Float32:
        """Run GPT forward pass. Returns mean cross-entropy loss if `len(targets) > 0`, else 0.0."""
        var B = self.batch_size
        if len(idx) == 0 or len(idx) % B != 0:
            raise Error("GPT.forward: idx length must be a positive multiple of batch_size")
        var T = len(idx) // B
        if T > self.config.block_size:
            raise Error(
                "GPT.forward: sequence length T="
                + String(T)
                + " exceeds block_size="
                + String(self.config.block_size)
            )
        if T > self.max_seq_len:
            raise Error(
                "GPT.forward: sequence length T="
                + String(T)
                + " exceeds max_seq_len="
                + String(self.max_seq_len)
            )
        self.cur_seq_len = T
        var BT = B * T
        var C = self.config.n_embd
        var H = self.config.n_head
        var hs = C // H
        var V = self.config.vocab_size
        for k in range(len(idx)):
            if idx[k] < 0 or Int(idx[k]) >= V:
                raise Error("GPT.forward: token ID in idx out of range [0, vocab_size)")
        if len(targets) > 0:
            for k in range(len(targets)):
                if targets[k] < 0 or Int(targets[k]) >= V:
                    raise Error("GPT.forward: token ID in targets out of range [0, vocab_size)")
        var scale = Float32(1.0) / sqrt(Float32(hs))
        var has_bias = self.config.bias
        var drop_p = self.config.dropout

        _upload_int32(ctx, idx, self.idx_gpu)
        self.use_doc_mask = len(doc_ids) > 0
        if self.use_doc_mask:
            if len(doc_ids) != BT:
                raise Error("GPT.forward: doc_ids length must match idx length")
            _upload_int32(ctx, doc_ids, self.doc_ids_gpu)
        embedding_fwd(
            ctx,
            self.idx_gpu,
            self.params.wte,
            self.params.wpe,
            self.emb_raw,
            B,
            T,
            C,
            not self.config.use_rope,
        )
        dropout_fwd(
            ctx, self.emb_raw, self.emb_drop, self.emb_drop_mask, drop_p, seed + 1, train_mode
        )

        for l in range(self.config.n_layer):
            # Residual input to block l
            if l == 0:
                ctx.enqueue_copy(self.blocks_act[l].res2.device_buffer, self.emb_drop.device_buffer)
            else:
                ctx.enqueue_copy(
                    self.blocks_act[l].res2.device_buffer,
                    self.blocks_act[l - 1].res2.device_buffer,
                )
            # 1. Pre-attention LayerNorm
            layernorm_fwd(
                ctx,
                self.blocks_act[l].res2,
                self.params.blocks[l].ln1_w,
                self.params.blocks[l].ln1_b,
                self.blocks_act[l].ln1_out,
                self.blocks_act[l].ln1_mean,
                self.blocks_act[l].ln1_rstd,
                BT,
                C,
                1e-5,
                has_bias,
            )
            # 2. QKV projection: [BT, C] @ [3C, C]^T -> [BT, 3C] (shared d_qkv scratch)
            matmul_nt(
                ctx,
                self.blocks_act[l].ln1_out,
                self.params.blocks[l].c_attn_w,
                self.d_qkv,
                BT,
                3 * C,
                C,
            )
            if has_bias:
                add_bias_fwd(
                    ctx, self.d_qkv, self.params.blocks[l].c_attn_b, BT, 3 * C
                )
            # 3. Split Q, K, V into [B*H, T, hs]
            ctx.enqueue_function[_qkv_split_kernel](
                self.d_qkv.device_buffer,
                self.blocks_act[l].q.device_buffer,
                self.blocks_act[l].k.device_buffer,
                self.blocks_act[l].v.device_buffer,
                Int32(B),
                Int32(T),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BT * C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
            # 3b. Optional RoPE rotation on Q and K
            if self.config.use_rope:
                rope_fwd(ctx, self.blocks_act[l].q, B, H, T, hs, 0, self.config.rope_theta)
                rope_fwd(ctx, self.blocks_act[l].k, B, H, T, hs, 0, self.config.rope_theta)
            # 4. Attention scores = Q @ K^T: [B*H, T, hs] @ [B*H, T, hs]^T -> [B*H, T, T] (shared d_att_scores scratch)
            matmul_nt(
                ctx,
                self.blocks_act[l].q,
                self.blocks_act[l].k,
                self.d_att_scores,
                T,
                T,
                hs,
                B * H,
            )
            # 5. Causal scaled softmax (optionally document-masked) + attention dropout
            if self.use_doc_mask:
                doc_causal_softmax_fwd(
                    ctx,
                    self.d_att_scores,
                    self.blocks_act[l].att_probs,
                    self.doc_ids_gpu,
                    B,
                    H,
                    T,
                    scale,
                )
            else:
                causal_softmax_fwd(
                    ctx,
                    self.d_att_scores,
                    self.blocks_act[l].att_probs,
                    B,
                    H,
                    T,
                    scale,
                )
            dropout_fwd(
                ctx,
                self.blocks_act[l].att_probs,
                self.blocks_act[l].att_probs_drop,
                self.blocks_act[l].att_drop_mask,
                drop_p,
                seed + UInt64(100 + l * 10),
                train_mode,
            )
            # 6. Attention output = att_probs_drop @ V -> [B*H, T, hs] (shared d_att_out_heads scratch)
            matmul_nn(
                ctx,
                self.blocks_act[l].att_probs_drop,
                self.blocks_act[l].v,
                self.d_att_out_heads,
                T,
                hs,
                T,
                B * H,
            )
            # 7. Merge heads [B*H, T, hs] -> [BT, C]
            ctx.enqueue_function[_heads_merge_kernel](
                self.d_att_out_heads.device_buffer,
                self.blocks_act[l].att_out.device_buffer,
                Int32(B),
                Int32(T),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BT * C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
            # 8. Output projection + dropout + residual (shared d_res scratch)
            matmul_nt(
                ctx,
                self.blocks_act[l].att_out,
                self.params.blocks[l].c_proj_w,
                self.d_res,
                BT,
                C,
                C,
            )
            if has_bias:
                add_bias_fwd(
                    ctx, self.d_res, self.params.blocks[l].c_proj_b, BT, C
                )
            dropout_fwd(
                ctx,
                self.d_res,
                self.d_res_tmp,
                self.blocks_act[l].proj_drop_mask,
                drop_p,
                seed + UInt64(101 + l * 10),
                train_mode,
            )
            add_into(ctx, self.blocks_act[l].res2, self.d_res_tmp, self.blocks_act[l].res1)

            # 9. Pre-MLP LayerNorm
            layernorm_fwd(
                ctx,
                self.blocks_act[l].res1,
                self.params.blocks[l].ln2_w,
                self.params.blocks[l].ln2_b,
                self.blocks_act[l].ln2_out,
                self.blocks_act[l].ln2_mean,
                self.blocks_act[l].ln2_rstd,
                BT,
                C,
                1e-5,
                has_bias,
            )
            # 10. MLP: c_fc -> GELU -> c_proj -> dropout -> residual (shared d_res scratch)
            matmul_nt(
                ctx,
                self.blocks_act[l].ln2_out,
                self.params.blocks[l].mlp_fc_w,
                self.blocks_act[l].mlp_fc,
                BT,
                4 * C,
                C,
            )
            if has_bias:
                add_bias_fwd(
                    ctx, self.blocks_act[l].mlp_fc, self.params.blocks[l].mlp_fc_b, BT, 4 * C
                )
            gelu_fwd(ctx, self.blocks_act[l].mlp_fc, self.blocks_act[l].mlp_gelu)
            matmul_nt(
                ctx,
                self.blocks_act[l].mlp_gelu,
                self.params.blocks[l].mlp_proj_w,
                self.d_res,
                BT,
                C,
                4 * C,
            )
            if has_bias:
                add_bias_fwd(
                    ctx, self.d_res, self.params.blocks[l].mlp_proj_b, BT, C
                )
            dropout_fwd(
                ctx,
                self.d_res,
                self.d_res_tmp,
                self.blocks_act[l].mlp_drop_mask,
                drop_p,
                seed + UInt64(102 + l * 10),
                train_mode,
            )
            add_into(ctx, self.blocks_act[l].res1, self.d_res_tmp, self.blocks_act[l].res2)

        # Final LayerNorm & tied LM head
        var last_idx = self.config.n_layer - 1
        layernorm_fwd(
            ctx,
            self.blocks_act[last_idx].res2,
            self.params.ln_f_w,
            self.params.ln_f_b,
            self.ln_f_out,
            self.ln_f_mean,
            self.ln_f_rstd,
            BT,
            C,
            1e-5,
            has_bias,
        )
        matmul_nt(ctx, self.ln_f_out, self.params.wte, self.logits, BT, V, C)

        if len(targets) == 0:
            ctx.synchronize()
            return 0.0

        if len(targets) != BT:
            raise Error("GPT.forward: targets length must match idx length")
        _upload_int32(ctx, targets, self.targets_gpu)
        return cross_entropy_fwd_bwd_inplace(
            ctx, self.logits, self.targets_gpu, B, T, V
        )

    def backward(mut self, ctx: DeviceContext) raises:
        """Run explicit GPT backward pass, accumulating into `self.grads`."""
        self.backward_head(ctx)
        self.backward_trunk(ctx)

    def backward_head(mut self, ctx: DeviceContext) raises:
        """Backprop `self.logits` (`dlogits`) through LM head and `ln_f` into `self.d_res`."""
        var B = self.batch_size
        var T = self.cur_seq_len
        var BT = B * T
        var C = self.config.n_embd
        var V = self.config.vocab_size
        var has_bias = self.config.bias

        # 1. LM head backward (weight-tied to wte; self.logits holds dlogits in-place)
        matmul_nn(ctx, self.logits, self.params.wte, self.d_ln, BT, C, V)
        matmul_tn(ctx, self.logits, self.ln_f_out, self.grads.wte, V, C, BT, 1, True)

        # 2. Final LayerNorm backward
        var last_idx = self.config.n_layer - 1
        layernorm_bwd(
            ctx,
            self.d_ln,
            self.blocks_act[last_idx].res2,
            self.params.ln_f_w,
            self.ln_f_mean,
            self.ln_f_rstd,
            self.d_res,
            self.grads.ln_f_w,
            self.grads.ln_f_b,
            BT,
            C,
            has_bias,
        )

    def backward_trunk(mut self, ctx: DeviceContext) raises:
        """Backprop `self.d_res` through all Transformer blocks and embeddings."""
        var B = self.batch_size
        var T = self.cur_seq_len
        var BT = B * T
        var C = self.config.n_embd
        var H = self.config.n_head
        var hs = C // H
        var scale = Float32(1.0) / sqrt(Float32(hs))
        var has_bias = self.config.bias
        var drop_p = self.config.dropout

        # 3. Transformer blocks in reverse
        for rev in range(self.config.n_layer):
            var l = self.config.n_layer - 1 - rev

            # MLP dropout + c_proj backward
            dropout_bwd(
                ctx,
                self.d_res,
                self.blocks_act[l].mlp_drop_mask,
                self.d_res_tmp,
                drop_p,
            )
            if has_bias:
                add_bias_bwd(ctx, self.d_res_tmp, self.grads.blocks[l].mlp_proj_b, BT, C)
            matmul_nn(
                ctx,
                self.d_res_tmp,
                self.params.blocks[l].mlp_proj_w,
                self.d_mlp_gelu,
                BT,
                4 * C,
                C,
            )
            matmul_tn(
                ctx,
                self.d_res_tmp,
                self.blocks_act[l].mlp_gelu,
                self.grads.blocks[l].mlp_proj_w,
                C,
                4 * C,
                BT,
                1,
                True,
            )

            # GELU + c_fc backward
            gelu_bwd(ctx, self.blocks_act[l].mlp_fc, self.d_mlp_gelu, self.d_mlp_fc)
            if has_bias:
                add_bias_bwd(ctx, self.d_mlp_fc, self.grads.blocks[l].mlp_fc_b, BT, 4 * C)
            matmul_nn(
                ctx,
                self.d_mlp_fc,
                self.params.blocks[l].mlp_fc_w,
                self.d_ln,
                BT,
                C,
                4 * C,
            )
            matmul_tn(
                ctx,
                self.d_mlp_fc,
                self.blocks_act[l].ln2_out,
                self.grads.blocks[l].mlp_fc_w,
                4 * C,
                C,
                BT,
                1,
                True,
            )

            # Pre-MLP LayerNorm backward + residual add
            layernorm_bwd(
                ctx,
                self.d_ln,
                self.blocks_act[l].res1,
                self.params.blocks[l].ln2_w,
                self.blocks_act[l].ln2_mean,
                self.blocks_act[l].ln2_rstd,
                self.d_res_tmp,
                self.grads.blocks[l].ln2_w,
                self.grads.blocks[l].ln2_b,
                BT,
                C,
                has_bias,
            )
            add_inplace(ctx, self.d_res, self.d_res_tmp)

            # Attention output projection backward
            dropout_bwd(
                ctx,
                self.d_res,
                self.blocks_act[l].proj_drop_mask,
                self.d_res_tmp,
                drop_p,
            )
            if has_bias:
                add_bias_bwd(ctx, self.d_res_tmp, self.grads.blocks[l].c_proj_b, BT, C)
            matmul_nn(
                ctx,
                self.d_res_tmp,
                self.params.blocks[l].c_proj_w,
                self.d_att_out,
                BT,
                C,
                C,
            )
            matmul_tn(
                ctx,
                self.d_res_tmp,
                self.blocks_act[l].att_out,
                self.grads.blocks[l].c_proj_w,
                C,
                C,
                BT,
                1,
                True,
            )

            # Split d_att_out [BT, C] -> d_att_out_heads [B*H, T, hs]
            ctx.enqueue_function[_heads_split_kernel](
                self.d_att_out.device_buffer,
                self.d_att_out_heads.device_buffer,
                Int32(B),
                Int32(T),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BT * C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )

            # att_out_heads = att_probs_drop @ V
            matmul_nt(
                ctx,
                self.d_att_out_heads,
                self.blocks_act[l].v,
                self.d_att_probs_drop,
                T,
                T,
                hs,
                B * H,
            )
            matmul_tn(
                ctx,
                self.blocks_act[l].att_probs_drop,
                self.d_att_out_heads,
                self.d_v,
                T,
                hs,
                T,
                B * H,
                False,
            )

            # Attention dropout + causal softmax backward
            dropout_bwd(
                ctx,
                self.d_att_probs_drop,
                self.blocks_act[l].att_drop_mask,
                self.d_att_probs,
                drop_p,
            )
            if self.use_doc_mask:
                doc_causal_softmax_bwd(
                    ctx,
                    self.d_att_probs,
                    self.blocks_act[l].att_probs,
                    self.d_att_scores,
                    self.doc_ids_gpu,
                    B,
                    H,
                    T,
                    scale,
                )
            else:
                causal_softmax_bwd(
                    ctx,
                    self.d_att_probs,
                    self.blocks_act[l].att_probs,
                    self.d_att_scores,
                    B,
                    H,
                    T,
                    scale,
                )

            # att_scores = Q @ K^T -> dQ = d_att_scores @ K, dK = d_att_scores^T @ Q
            matmul_nn(
                ctx,
                self.d_att_scores,
                self.blocks_act[l].k,
                self.d_q,
                T,
                hs,
                T,
                B * H,
            )
            matmul_tn(
                ctx,
                self.d_att_scores,
                self.blocks_act[l].q,
                self.d_k,
                T,
                hs,
                T,
                B * H,
                False,
            )
            if self.config.use_rope:
                rope_bwd(ctx, self.d_q, B, H, T, hs, 0, self.config.rope_theta)
                rope_bwd(ctx, self.d_k, B, H, T, hs, 0, self.config.rope_theta)

            # Merge dQ, dK, dV -> dqkv [BT, 3*C]
            ctx.enqueue_function[_qkv_merge_grad_kernel](
                self.d_q.device_buffer,
                self.d_k.device_buffer,
                self.d_v.device_buffer,
                self.d_qkv.device_buffer,
                Int32(B),
                Int32(T),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BT * C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )

            # QKV linear backward
            if has_bias:
                add_bias_bwd(ctx, self.d_qkv, self.grads.blocks[l].c_attn_b, BT, 3 * C)
            matmul_nn(
                ctx,
                self.d_qkv,
                self.params.blocks[l].c_attn_w,
                self.d_ln,
                BT,
                C,
                3 * C,
            )
            matmul_tn(
                ctx,
                self.d_qkv,
                self.blocks_act[l].ln1_out,
                self.grads.blocks[l].c_attn_w,
                3 * C,
                C,
                BT,
                1,
                True,
            )

            # Pre-attention LayerNorm backward + residual add
            # Input to block l was emb_drop (if l==0) or blocks_act[l-1].res2
            if l == 0:
                layernorm_bwd(
                    ctx,
                    self.d_ln,
                    self.emb_drop,
                    self.params.blocks[l].ln1_w,
                    self.blocks_act[l].ln1_mean,
                    self.blocks_act[l].ln1_rstd,
                    self.d_res_tmp,
                    self.grads.blocks[l].ln1_w,
                    self.grads.blocks[l].ln1_b,
                    BT,
                    C,
                    has_bias,
                )
            else:
                layernorm_bwd(
                    ctx,
                    self.d_ln,
                    self.blocks_act[l - 1].res2,
                    self.params.blocks[l].ln1_w,
                    self.blocks_act[l].ln1_mean,
                    self.blocks_act[l].ln1_rstd,
                    self.d_res_tmp,
                    self.grads.blocks[l].ln1_w,
                    self.grads.blocks[l].ln1_b,
                    BT,
                    C,
                    has_bias,
                )
            add_inplace(ctx, self.d_res, self.d_res_tmp)

        # 4. Embedding dropout & embedding backward
        dropout_bwd(ctx, self.d_res, self.emb_drop_mask, self.d_res_tmp, drop_p)
        embedding_bwd(
            ctx,
            self.idx_gpu,
            self.d_res_tmp,
            self.grads.wte,
            self.grads.wpe,
            B,
            T,
            C,
            not self.config.use_rope,
        )
        ctx.synchronize()

    def forward_kv_step(
        mut self,
        ctx: DeviceContext,
        token_id: Int32,
        pos: Int,
        mut cache: KVCache,
    ) raises -> List[Float32]:
        """Run single-token (`B=1, T=1`) incremental forward pass using `cache`, returning logits `[vocab_size]`."""
        if pos < 0 or pos >= self.config.block_size:
            raise Error("GPT.forward_kv_step: pos out of range [0, block_size)")
        var C = self.config.n_embd
        var H = self.config.n_head
        var hs = C // H
        var V = self.config.vocab_size
        var scale = Float32(1.0) / sqrt(Float32(hs))
        var has_bias = self.config.bias

        if self.config.use_rope:
            ctx.enqueue_function[_single_embed_kernel[False]](
                self.params.wte.device_buffer,
                self.params.wpe.device_buffer,
                self.emb_drop.device_buffer,
                token_id,
                Int32(pos),
                Int32(C),
                grid_dim=ceildiv(C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
        else:
            ctx.enqueue_function[_single_embed_kernel[True]](
                self.params.wte.device_buffer,
                self.params.wpe.device_buffer,
                self.emb_drop.device_buffer,
                token_id,
                Int32(pos),
                Int32(C),
                grid_dim=ceildiv(C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )

        for l in range(self.config.n_layer):
            if l == 0:
                ctx.enqueue_copy(self.blocks_act[l].res2.device_buffer, self.emb_drop.device_buffer)
            else:
                ctx.enqueue_copy(
                    self.blocks_act[l].res2.device_buffer,
                    self.blocks_act[l - 1].res2.device_buffer,
                )

            layernorm_fwd(
                ctx,
                self.blocks_act[l].res2,
                self.params.blocks[l].ln1_w,
                self.params.blocks[l].ln1_b,
                self.blocks_act[l].ln1_out,
                self.blocks_act[l].ln1_mean,
                self.blocks_act[l].ln1_rstd,
                1,
                C,
                1e-5,
                has_bias,
            )
            matmul_nt(
                ctx,
                self.blocks_act[l].ln1_out,
                self.params.blocks[l].c_attn_w,
                self.d_qkv,
                1,
                3 * C,
                C,
            )
            if has_bias:
                add_bias_fwd(ctx, self.d_qkv, self.params.blocks[l].c_attn_b, 1, 3 * C)

            ctx.enqueue_function[_qkv_split_kernel](
                self.d_qkv.device_buffer,
                self.blocks_act[l].q.device_buffer,
                self.blocks_act[l].k.device_buffer,
                self.blocks_act[l].v.device_buffer,
                Int32(1),
                Int32(1),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
            if self.config.use_rope:
                rope_fwd(ctx, self.blocks_act[l].q, 1, H, 1, hs, pos, self.config.rope_theta)
                rope_fwd(ctx, self.blocks_act[l].k, 1, H, 1, hs, pos, self.config.rope_theta)

            ctx.enqueue_function[_kv_cache_append_kernel](
                self.blocks_act[l].k.device_buffer,
                self.blocks_act[l].v.device_buffer,
                cache.k_layers[l].device_buffer,
                cache.v_layers[l].device_buffer,
                Int32(pos),
                Int32(cache.block_size),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
            ctx.enqueue_function[_kv_cache_attn_kernel](
                self.blocks_act[l].q.device_buffer,
                cache.k_layers[l].device_buffer,
                cache.v_layers[l].device_buffer,
                self.blocks_act[l].att_out.device_buffer,
                Int32(pos),
                Int32(cache.block_size),
                Int32(hs),
                scale,
                grid_dim=H,
                block_dim=128,
            )
            matmul_nt(
                ctx,
                self.blocks_act[l].att_out,
                self.params.blocks[l].c_proj_w,
                self.d_res,
                1,
                C,
                C,
            )
            if has_bias:
                add_bias_fwd(ctx, self.d_res, self.params.blocks[l].c_proj_b, 1, C)
            add_into(ctx, self.blocks_act[l].res2, self.d_res, self.blocks_act[l].res1)

            layernorm_fwd(
                ctx,
                self.blocks_act[l].res1,
                self.params.blocks[l].ln2_w,
                self.params.blocks[l].ln2_b,
                self.blocks_act[l].ln2_out,
                self.blocks_act[l].ln2_mean,
                self.blocks_act[l].ln2_rstd,
                1,
                C,
                1e-5,
                has_bias,
            )
            matmul_nt(
                ctx,
                self.blocks_act[l].ln2_out,
                self.params.blocks[l].mlp_fc_w,
                self.blocks_act[l].mlp_fc,
                1,
                4 * C,
                C,
            )
            if has_bias:
                add_bias_fwd(ctx, self.blocks_act[l].mlp_fc, self.params.blocks[l].mlp_fc_b, 1, 4 * C)
            gelu_fwd(ctx, self.blocks_act[l].mlp_fc, self.blocks_act[l].mlp_gelu)
            matmul_nt(
                ctx,
                self.blocks_act[l].mlp_gelu,
                self.params.blocks[l].mlp_proj_w,
                self.d_res,
                1,
                C,
                4 * C,
            )
            if has_bias:
                add_bias_fwd(ctx, self.d_res, self.params.blocks[l].mlp_proj_b, 1, C)
            add_into(ctx, self.blocks_act[l].res1, self.d_res, self.blocks_act[l].res2)

        var last_idx = self.config.n_layer - 1
        layernorm_fwd(
            ctx,
            self.blocks_act[last_idx].res2,
            self.params.ln_f_w,
            self.params.ln_f_b,
            self.ln_f_out,
            self.ln_f_mean,
            self.ln_f_rstd,
            1,
            C,
            1e-5,
            has_bias,
        )
        matmul_nt(ctx, self.ln_f_out, self.params.wte, self.logits, 1, V, C)
        cache.cur_len = pos + 1
        return self.logits.slice_to_host(ctx, 0, V)
