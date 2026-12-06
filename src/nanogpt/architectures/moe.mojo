"""Mixture-of-Experts (MoE) Language Model on Apple Silicon Metal GPU.

Architecture (Switch / Mixtral-style Sparse Top-k MoE):
  - Token + learned positional embeddings
  - L x MoETransformerBlock:
      - Pre-LN1 -> Causal Multi-Head Self-Attention -> Residual
      - Pre-LN2 -> Top-k Sparse MoE FFN -> Residual:
          - Router: logits = x_norm @ gate_w.T  [BT, E]
          - Top-k selection + softmax over selected k experts
          - Load-balancing auxiliary loss (Switch Transformer):
              L_aux = alpha * E * sum_e (f_e * P_e)
            where f_e is fraction of routed slots and P_e is mean router prob
          - Weighted sum of selected expert MLPs (Linear -> GELU -> Linear)
  - Final LayerNorm -> LM head (weight-tied with token embeddings)
"""

from std.math import ceildiv, exp, sqrt
from std.memory import stack_allocation
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn
from nanogpt.kernels.elementwise import (
    add_into,
    add_inplace,
    add_bias_fwd,
    add_bias_bwd,
    gelu_fwd,
    gelu_bwd,
)
from nanogpt.kernels.layernorm import layernorm_fwd, layernorm_bwd
from nanogpt.kernels.attention import causal_softmax_fwd, causal_softmax_bwd
from nanogpt.kernels.loss import cross_entropy_fwd_bwd_inplace
from nanogpt.kernels.optimizer import adamw_step
from nanogpt.model import (
    _init_normal_tensor,
    _init_ones_tensor,
    _upload_int32,
    _qkv_split_kernel,
    _qkv_merge_grad_kernel,
    _heads_merge_kernel,
    _heads_split_kernel,
)


def _moe_embed_fwd_kernel(
    wte: Pointer[Float32, ImmutAnyOrigin],
    wpe: Pointer[Float32, ImmutAnyOrigin],
    tok_ids: Pointer[Int32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    T: Int32,
    C: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(BT) * Int(C)
    if idx < total:
        var bt = idx // Int(C)
        var c = idx % Int(C)
        var t = bt % Int(T)
        var tok = Int(tok_ids[unsafe_offset=bt])
        dst[unsafe_offset=idx] = wte[unsafe_offset=tok * Int(C) + c] + wpe[unsafe_offset=t * Int(C) + c]


def _moe_embed_bwd_kernel(
    d_out: Pointer[Float32, ImmutAnyOrigin],
    tok_ids: Pointer[Int32, ImmutAnyOrigin],
    d_wte: Pointer[Float32, MutAnyOrigin],
    d_wpe: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    C: Int32,
):
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c < Int(C):
        for b in range(Int(B)):
            for t in range(Int(T)):
                var bt = b * Int(T) + t
                var tok = Int(tok_ids[unsafe_offset=bt])
                var g = d_out[unsafe_offset=bt * Int(C) + c]
                d_wte[unsafe_offset=tok * Int(C) + c] = d_wte[unsafe_offset=tok * Int(C) + c] + g
                d_wpe[unsafe_offset=t * Int(C) + c] = d_wpe[unsafe_offset=t * Int(C) + c] + g


def _copy_to_slot_kernel(
    src: Pointer[Float32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    slot_offset: Int32,
    count: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(count):
        dst[unsafe_offset=Int(slot_offset) + idx] = src[unsafe_offset=idx]


def _copy_from_slot_kernel(
    src: Pointer[Float32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    slot_offset: Int32,
    count: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(count):
        dst[unsafe_offset=idx] = src[unsafe_offset=Int(slot_offset) + idx]


def _moe_topk_router_fwd_kernel(
    logits: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, MutAnyOrigin],
    topk_idx: Pointer[Int32, MutAnyOrigin],
    topk_w: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    E: Int32,
    K: Int32,
):
    var n = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if n >= Int(BT):
        return
    var base = n * Int(E)

    # Full softmax probabilities over all E experts (for load-balancing aux loss)
    var max_all = logits[unsafe_offset=base]
    for e in range(1, Int(E)):
        var v = logits[unsafe_offset=base + e]
        if v > max_all:
            max_all = v
    var sum_all = Float32(0.0)
    for e in range(Int(E)):
        var p = exp(logits[unsafe_offset=base + e] - max_all)
        probs[unsafe_offset=base + e] = p
        sum_all += p
    var inv_all = Float32(1.0) / sum_all
    for e in range(Int(E)):
        probs[unsafe_offset=base + e] = probs[unsafe_offset=base + e] * inv_all

    # Select top-K experts greedily
    var used = stack_allocation[64, Int32]()
    for e in range(Int(E)):
        used[unsafe_offset=e] = Int32(0)

    var kbase = n * Int(K)
    var max_k = Float32(-1e30)
    for j in range(Int(K)):
        var best_e = Int32(-1)
        var best_v = Float32(-1e30)
        for e in range(Int(E)):
            if used[unsafe_offset=e] == Int32(0):
                var v = logits[unsafe_offset=base + e]
                if v > best_v:
                    best_v = v
                    best_e = Int32(e)
        used[unsafe_offset=Int(best_e)] = Int32(1)
        topk_idx[unsafe_offset=kbase + j] = best_e
        topk_w[unsafe_offset=kbase + j] = best_v
        if best_v > max_k:
            max_k = best_v

    # Softmax over selected top-K logits
    var sum_k = Float32(0.0)
    for j in range(Int(K)):
        var p = exp(topk_w[unsafe_offset=kbase + j] - max_k)
        topk_w[unsafe_offset=kbase + j] = p
        sum_k += p
    var inv_k = Float32(1.0) / sum_k
    for j in range(Int(K)):
        topk_w[unsafe_offset=kbase + j] = topk_w[unsafe_offset=kbase + j] * inv_k


def _moe_combine_fwd_kernel(
    expert_out: Pointer[Float32, ImmutAnyOrigin],
    topk_idx: Pointer[Int32, ImmutAnyOrigin],
    topk_w: Pointer[Float32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    C: Int32,
    K: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(BT) * Int(C)
    if idx < total:
        var n = idx // Int(C)
        var kbase = n * Int(K)
        var acc = Float32(0.0)
        for j in range(Int(K)):
            var e = Int(topk_idx[unsafe_offset=kbase + j])
            var w = topk_w[unsafe_offset=kbase + j]
            acc += w * expert_out[unsafe_offset=e * total + idx]
        dst[unsafe_offset=idx] = acc


def _moe_combine_bwd_expert_kernel(
    d_out: Pointer[Float32, ImmutAnyOrigin],
    topk_idx: Pointer[Int32, ImmutAnyOrigin],
    topk_w: Pointer[Float32, ImmutAnyOrigin],
    d_expert_out: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    C: Int32,
    E: Int32,
    K: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(BT) * Int(C)
    if idx < total:
        var n = idx // Int(C)
        var dy = d_out[unsafe_offset=idx]
        for e in range(Int(E)):
            d_expert_out[unsafe_offset=e * total + idx] = Float32(0.0)
        var kbase = n * Int(K)
        for j in range(Int(K)):
            var e = Int(topk_idx[unsafe_offset=kbase + j])
            var w = topk_w[unsafe_offset=kbase + j]
            d_expert_out[unsafe_offset=e * total + idx] = w * dy


def _moe_router_bwd_kernel(
    d_out: Pointer[Float32, ImmutAnyOrigin],
    expert_out: Pointer[Float32, ImmutAnyOrigin],
    probs: Pointer[Float32, ImmutAnyOrigin],
    topk_idx: Pointer[Int32, ImmutAnyOrigin],
    topk_w: Pointer[Float32, ImmutAnyOrigin],
    f_expert: Pointer[Float32, ImmutAnyOrigin],
    d_logits: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    C: Int32,
    E: Int32,
    K: Int32,
    aux_coeff: Float32,
):
    var n = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if n >= Int(BT):
        return
    var total = Int(BT) * Int(C)
    var kbase = n * Int(K)
    var ebase = n * Int(E)

    # 1) Gradient from top-k softmax combination
    var d_w = stack_allocation[16, Float32]()
    var dot_w = Float32(0.0)
    for j in range(Int(K)):
        var e = Int(topk_idx[unsafe_offset=kbase + j])
        var acc = Float32(0.0)
        var row_off = n * Int(C)
        var e_off = e * total + row_off
        for c in range(Int(C)):
            acc += d_out[unsafe_offset=row_off + c] * expert_out[unsafe_offset=e_off + c]
        d_w[unsafe_offset=j] = acc
        dot_w += topk_w[unsafe_offset=kbase + j] * acc

    for e in range(Int(E)):
        d_logits[unsafe_offset=ebase + e] = Float32(0.0)

    for j in range(Int(K)):
        var e = Int(topk_idx[unsafe_offset=kbase + j])
        var w = topk_w[unsafe_offset=kbase + j]
        d_logits[unsafe_offset=ebase + e] = d_logits[unsafe_offset=ebase + e] + w * (d_w[unsafe_offset=j] - dot_w)

    # 2) Gradient from Switch load-balancing auxiliary loss:
    #    L_aux = aux_coeff * E * sum_e f_e * P_e
    if aux_coeff > Float32(0.0):
        var scale = aux_coeff * Float32(E) / Float32(BT)
        var dot_p = Float32(0.0)
        for e in range(Int(E)):
            dot_p += probs[unsafe_offset=ebase + e] * (scale * f_expert[unsafe_offset=e])
        for e in range(Int(E)):
            var p = probs[unsafe_offset=ebase + e]
            var g = scale * f_expert[unsafe_offset=e]
            d_logits[unsafe_offset=ebase + e] = d_logits[unsafe_offset=ebase + e] + p * (g - dot_p)


struct MoEConfig(Copyable, Movable):
    var vocab_size: Int
    var block_size: Int
    var n_layer: Int
    var n_head: Int
    var n_embd: Int
    var n_experts: Int
    var top_k: Int
    var aux_loss_coeff: Float32

    def __init__(
        out self,
        vocab_size: Int = 65,
        block_size: Int = 64,
        n_layer: Int = 2,
        n_head: Int = 4,
        n_embd: Int = 64,
        n_experts: Int = 4,
        top_k: Int = 2,
        aux_loss_coeff: Float32 = 0.01,
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.n_experts = n_experts
        self.top_k = top_k
        self.aux_loss_coeff = aux_loss_coeff


struct MoEBlock(Movable):
    var ln1_g: GpuTensor
    var ln1_b: GpuTensor
    var qkv_w: GpuTensor
    var qkv_b: GpuTensor
    var proj_w: GpuTensor
    var proj_b: GpuTensor

    var ln2_g: GpuTensor
    var ln2_b: GpuTensor
    var gate_w: GpuTensor
    var exp_fc_w: List[GpuTensor]
    var exp_fc_b: List[GpuTensor]
    var exp_proj_w: List[GpuTensor]
    var exp_proj_b: List[GpuTensor]

    var d_ln1_g: GpuTensor
    var d_ln1_b: GpuTensor
    var d_qkv_w: GpuTensor
    var d_qkv_b: GpuTensor
    var d_proj_w: GpuTensor
    var d_proj_b: GpuTensor
    var d_ln2_g: GpuTensor
    var d_ln2_b: GpuTensor
    var d_gate_w: GpuTensor
    var d_exp_fc_w: List[GpuTensor]
    var d_exp_fc_b: List[GpuTensor]
    var d_exp_proj_w: List[GpuTensor]
    var d_exp_proj_b: List[GpuTensor]

    var m_ln1_g: GpuTensor; var v_ln1_g: GpuTensor
    var m_ln1_b: GpuTensor; var v_ln1_b: GpuTensor
    var m_qkv_w: GpuTensor; var v_qkv_w: GpuTensor
    var m_qkv_b: GpuTensor; var v_qkv_b: GpuTensor
    var m_proj_w: GpuTensor; var v_proj_w: GpuTensor
    var m_proj_b: GpuTensor; var v_proj_b: GpuTensor
    var m_ln2_g: GpuTensor; var v_ln2_g: GpuTensor
    var m_ln2_b: GpuTensor; var v_ln2_b: GpuTensor
    var m_gate_w: GpuTensor; var v_gate_w: GpuTensor
    var m_exp_fc_w: List[GpuTensor]; var v_exp_fc_w: List[GpuTensor]
    var m_exp_fc_b: List[GpuTensor]; var v_exp_fc_b: List[GpuTensor]
    var m_exp_proj_w: List[GpuTensor]; var v_exp_proj_w: List[GpuTensor]
    var m_exp_proj_b: List[GpuTensor]; var v_exp_proj_b: List[GpuTensor]

    var x_in: GpuTensor
    var ln1_out: GpuTensor
    var ln1_mean: GpuTensor
    var ln1_rstd: GpuTensor
    var qkv: GpuTensor
    var q: GpuTensor
    var k: GpuTensor
    var v: GpuTensor
    var att_scores: GpuTensor
    var att_probs: GpuTensor
    var att_out_heads: GpuTensor
    var att_out: GpuTensor
    var att_proj: GpuTensor
    var resid1: GpuTensor

    var ln2_out: GpuTensor
    var ln2_mean: GpuTensor
    var ln2_rstd: GpuTensor
    var router_logits: GpuTensor
    var router_probs: GpuTensor
    var topk_idx: DeviceBuffer[DType.int32]
    var topk_w: GpuTensor
    var f_expert: GpuTensor
    var exp_h: List[GpuTensor]
    var exp_act: List[GpuTensor]
    var exp_outs: GpuTensor
    var d_exp_outs: GpuTensor
    var moe_out: GpuTensor
    var out: GpuTensor

    def __init__(out self, ctx: DeviceContext, B: Int, T: Int, C: Int, n_head: Int, E: Int, K: Int) raises:
        var BT = B * T
        var nh = n_head
        var hs = C // n_head

        self.ln1_g = GpuTensor.zeros(ctx, C)
        self.ln1_b = GpuTensor.zeros(ctx, C)
        self.qkv_w = GpuTensor.zeros(ctx, 3 * C, C)
        self.qkv_b = GpuTensor.zeros(ctx, 3 * C)
        self.proj_w = GpuTensor.zeros(ctx, C, C)
        self.proj_b = GpuTensor.zeros(ctx, C)
        self.ln2_g = GpuTensor.zeros(ctx, C)
        self.ln2_b = GpuTensor.zeros(ctx, C)
        self.gate_w = GpuTensor.zeros(ctx, E, C)

        self.exp_fc_w = List[GpuTensor]()
        self.exp_fc_b = List[GpuTensor]()
        self.exp_proj_w = List[GpuTensor]()
        self.exp_proj_b = List[GpuTensor]()

        self.d_ln1_g = GpuTensor.zeros(ctx, C)
        self.d_ln1_b = GpuTensor.zeros(ctx, C)
        self.d_qkv_w = GpuTensor.zeros(ctx, 3 * C, C)
        self.d_qkv_b = GpuTensor.zeros(ctx, 3 * C)
        self.d_proj_w = GpuTensor.zeros(ctx, C, C)
        self.d_proj_b = GpuTensor.zeros(ctx, C)
        self.d_ln2_g = GpuTensor.zeros(ctx, C)
        self.d_ln2_b = GpuTensor.zeros(ctx, C)
        self.d_gate_w = GpuTensor.zeros(ctx, E, C)
        self.d_exp_fc_w = List[GpuTensor]()
        self.d_exp_fc_b = List[GpuTensor]()
        self.d_exp_proj_w = List[GpuTensor]()
        self.d_exp_proj_b = List[GpuTensor]()

        self.m_ln1_g = GpuTensor.zeros(ctx, C); self.v_ln1_g = GpuTensor.zeros(ctx, C)
        self.m_ln1_b = GpuTensor.zeros(ctx, C); self.v_ln1_b = GpuTensor.zeros(ctx, C)
        self.m_qkv_w = GpuTensor.zeros(ctx, 3 * C, C); self.v_qkv_w = GpuTensor.zeros(ctx, 3 * C, C)
        self.m_qkv_b = GpuTensor.zeros(ctx, 3 * C); self.v_qkv_b = GpuTensor.zeros(ctx, 3 * C)
        self.m_proj_w = GpuTensor.zeros(ctx, C, C); self.v_proj_w = GpuTensor.zeros(ctx, C, C)
        self.m_proj_b = GpuTensor.zeros(ctx, C); self.v_proj_b = GpuTensor.zeros(ctx, C)
        self.m_ln2_g = GpuTensor.zeros(ctx, C); self.v_ln2_g = GpuTensor.zeros(ctx, C)
        self.m_ln2_b = GpuTensor.zeros(ctx, C); self.v_ln2_b = GpuTensor.zeros(ctx, C)
        self.m_gate_w = GpuTensor.zeros(ctx, E, C); self.v_gate_w = GpuTensor.zeros(ctx, E, C)
        self.m_exp_fc_w = List[GpuTensor](); self.v_exp_fc_w = List[GpuTensor]()
        self.m_exp_fc_b = List[GpuTensor](); self.v_exp_fc_b = List[GpuTensor]()
        self.m_exp_proj_w = List[GpuTensor](); self.v_exp_proj_w = List[GpuTensor]()
        self.m_exp_proj_b = List[GpuTensor](); self.v_exp_proj_b = List[GpuTensor]()

        self.exp_h = List[GpuTensor]()
        self.exp_act = List[GpuTensor]()
        for _ in range(E):
            self.exp_fc_w.append(GpuTensor.zeros(ctx, 4 * C, C))
            self.exp_fc_b.append(GpuTensor.zeros(ctx, 4 * C))
            self.exp_proj_w.append(GpuTensor.zeros(ctx, C, 4 * C))
            self.exp_proj_b.append(GpuTensor.zeros(ctx, C))
            self.d_exp_fc_w.append(GpuTensor.zeros(ctx, 4 * C, C))
            self.d_exp_fc_b.append(GpuTensor.zeros(ctx, 4 * C))
            self.d_exp_proj_w.append(GpuTensor.zeros(ctx, C, 4 * C))
            self.d_exp_proj_b.append(GpuTensor.zeros(ctx, C))
            self.m_exp_fc_w.append(GpuTensor.zeros(ctx, 4 * C, C))
            self.v_exp_fc_w.append(GpuTensor.zeros(ctx, 4 * C, C))
            self.m_exp_fc_b.append(GpuTensor.zeros(ctx, 4 * C))
            self.v_exp_fc_b.append(GpuTensor.zeros(ctx, 4 * C))
            self.m_exp_proj_w.append(GpuTensor.zeros(ctx, C, 4 * C))
            self.v_exp_proj_w.append(GpuTensor.zeros(ctx, C, 4 * C))
            self.m_exp_proj_b.append(GpuTensor.zeros(ctx, C))
            self.v_exp_proj_b.append(GpuTensor.zeros(ctx, C))
            self.exp_h.append(GpuTensor.zeros(ctx, BT, 4 * C))
            self.exp_act.append(GpuTensor.zeros(ctx, BT, 4 * C))

        self.x_in = GpuTensor.zeros(ctx, BT, C)
        self.ln1_out = GpuTensor.zeros(ctx, BT, C)
        self.ln1_mean = GpuTensor.zeros(ctx, BT)
        self.ln1_rstd = GpuTensor.zeros(ctx, BT)
        self.qkv = GpuTensor.zeros(ctx, BT, 3 * C)
        self.q = GpuTensor.zeros(ctx, B * nh, T, hs)
        self.k = GpuTensor.zeros(ctx, B * nh, T, hs)
        self.v = GpuTensor.zeros(ctx, B * nh, T, hs)
        self.att_scores = GpuTensor.zeros(ctx, B * nh, T, T)
        self.att_probs = GpuTensor.zeros(ctx, B * nh, T, T)
        self.att_out_heads = GpuTensor.zeros(ctx, B * nh, T, hs)
        self.att_out = GpuTensor.zeros(ctx, BT, C)
        self.att_proj = GpuTensor.zeros(ctx, BT, C)
        self.resid1 = GpuTensor.zeros(ctx, BT, C)

        self.ln2_out = GpuTensor.zeros(ctx, BT, C)
        self.ln2_mean = GpuTensor.zeros(ctx, BT)
        self.ln2_rstd = GpuTensor.zeros(ctx, BT)
        self.router_logits = GpuTensor.zeros(ctx, BT, E)
        self.router_probs = GpuTensor.zeros(ctx, BT, E)
        self.topk_idx = ctx.enqueue_create_buffer[DType.int32](BT * K)
        self.topk_w = GpuTensor.zeros(ctx, BT, K)
        self.f_expert = GpuTensor.zeros(ctx, E)
        self.exp_outs = GpuTensor.zeros(ctx, E, BT, C)
        self.d_exp_outs = GpuTensor.zeros(ctx, E, BT, C)
        self.moe_out = GpuTensor.zeros(ctx, BT, C)
        self.out = GpuTensor.zeros(ctx, BT, C)


struct MoELM(Movable):
    var cfg: MoEConfig
    var batch_size: Int
    var wte: GpuTensor
    var wpe: GpuTensor
    var blocks: List[MoEBlock]
    var lnf_g: GpuTensor
    var lnf_b: GpuTensor

    var d_wte: GpuTensor
    var d_wpe: GpuTensor
    var d_lnf_g: GpuTensor
    var d_lnf_b: GpuTensor

    var m_wte: GpuTensor; var v_wte: GpuTensor
    var m_wpe: GpuTensor; var v_wpe: GpuTensor
    var m_lnf_g: GpuTensor; var v_lnf_g: GpuTensor
    var m_lnf_b: GpuTensor; var v_lnf_b: GpuTensor

    var tok_buf: DeviceBuffer[DType.int32]
    var tgt_buf: DeviceBuffer[DType.int32]
    var x_embed: GpuTensor
    var lnf_out: GpuTensor
    var lnf_mean: GpuTensor
    var lnf_rstd: GpuTensor
    var logits: GpuTensor

    var dx: GpuTensor
    var d_ln_out: GpuTensor
    var d_qkv: GpuTensor
    var d_q: GpuTensor
    var d_k: GpuTensor
    var d_v: GpuTensor
    var d_att_heads: GpuTensor
    var d_att_probs: GpuTensor
    var d_att_scores: GpuTensor
    var d_router_logits: GpuTensor
    var d_mlp_h: GpuTensor
    var d_mlp_act: GpuTensor
    var d_exp_x: GpuTensor
    var exp_tmp: GpuTensor

    def __init__(
        out self,
        cfg: MoEConfig,
        batch_size: Int,
        var wte: GpuTensor,
        var wpe: GpuTensor,
        var blocks: List[MoEBlock],
        var lnf_g: GpuTensor,
        var lnf_b: GpuTensor,
        var d_wte: GpuTensor,
        var d_wpe: GpuTensor,
        var d_lnf_g: GpuTensor,
        var d_lnf_b: GpuTensor,
        var m_wte: GpuTensor,
        var v_wte: GpuTensor,
        var m_wpe: GpuTensor,
        var v_wpe: GpuTensor,
        var m_lnf_g: GpuTensor,
        var v_lnf_g: GpuTensor,
        var m_lnf_b: GpuTensor,
        var v_lnf_b: GpuTensor,
        var tok_buf: DeviceBuffer[DType.int32],
        var tgt_buf: DeviceBuffer[DType.int32],
        var x_embed: GpuTensor,
        var lnf_out: GpuTensor,
        var lnf_mean: GpuTensor,
        var lnf_rstd: GpuTensor,
        var logits: GpuTensor,
        var dx: GpuTensor,
        var d_ln_out: GpuTensor,
        var d_qkv: GpuTensor,
        var d_q: GpuTensor,
        var d_k: GpuTensor,
        var d_v: GpuTensor,
        var d_att_heads: GpuTensor,
        var d_att_probs: GpuTensor,
        var d_att_scores: GpuTensor,
        var d_router_logits: GpuTensor,
        var d_mlp_h: GpuTensor,
        var d_mlp_act: GpuTensor,
        var d_exp_x: GpuTensor,
        var exp_tmp: GpuTensor,
    ):
        self.cfg = cfg.copy()
        self.batch_size = batch_size
        self.wte = wte^
        self.wpe = wpe^
        self.blocks = blocks^
        self.lnf_g = lnf_g^
        self.lnf_b = lnf_b^
        self.d_wte = d_wte^
        self.d_wpe = d_wpe^
        self.d_lnf_g = d_lnf_g^
        self.d_lnf_b = d_lnf_b^
        self.m_wte = m_wte^
        self.v_wte = v_wte^
        self.m_wpe = m_wpe^
        self.v_wpe = v_wpe^
        self.m_lnf_g = m_lnf_g^
        self.v_lnf_g = v_lnf_g^
        self.m_lnf_b = m_lnf_b^
        self.v_lnf_b = v_lnf_b^
        self.tok_buf = tok_buf^
        self.tgt_buf = tgt_buf^
        self.x_embed = x_embed^
        self.lnf_out = lnf_out^
        self.lnf_mean = lnf_mean^
        self.lnf_rstd = lnf_rstd^
        self.logits = logits^
        self.dx = dx^
        self.d_ln_out = d_ln_out^
        self.d_qkv = d_qkv^
        self.d_q = d_q^
        self.d_k = d_k^
        self.d_v = d_v^
        self.d_att_heads = d_att_heads^
        self.d_att_probs = d_att_probs^
        self.d_att_scores = d_att_scores^
        self.d_router_logits = d_router_logits^
        self.d_mlp_h = d_mlp_h^
        self.d_mlp_act = d_mlp_act^
        self.d_exp_x = d_exp_x^
        self.exp_tmp = exp_tmp^

    @staticmethod
    def create(ctx: DeviceContext, cfg: MoEConfig, batch_size: Int) raises -> MoELM:
        var B = batch_size
        var T = cfg.block_size
        var C = cfg.n_embd
        var V = cfg.vocab_size
        var nh = cfg.n_head
        var hs = C // nh
        var BT = B * T
        var E = cfg.n_experts
        var K = cfg.top_k

        var blocks = List[MoEBlock]()
        for _ in range(cfg.n_layer):
            blocks.append(MoEBlock(ctx, B, T, C, nh, E, K))

        return MoELM(
            cfg, B,
            GpuTensor.zeros(ctx, V, C),
            GpuTensor.zeros(ctx, T, C),
            blocks^,
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, V, C),
            GpuTensor.zeros(ctx, T, C),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, V, C), GpuTensor.zeros(ctx, V, C),
            GpuTensor.zeros(ctx, T, C), GpuTensor.zeros(ctx, T, C),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            ctx.enqueue_create_buffer[DType.int32](BT),
            ctx.enqueue_create_buffer[DType.int32](BT),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, BT, V),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, 3 * C),
            GpuTensor.zeros(ctx, B * nh, T, hs),
            GpuTensor.zeros(ctx, B * nh, T, hs),
            GpuTensor.zeros(ctx, B * nh, T, hs),
            GpuTensor.zeros(ctx, B * nh, T, hs),
            GpuTensor.zeros(ctx, B * nh, T, T),
            GpuTensor.zeros(ctx, B * nh, T, T),
            GpuTensor.zeros(ctx, BT, E),
            GpuTensor.zeros(ctx, BT, 4 * C),
            GpuTensor.zeros(ctx, BT, 4 * C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: Int = 42) raises:
        var std = Float32(0.02)
        var s = UInt64(seed + 1)
        _init_normal_tensor(ctx, self.wte, std, s)
        s = UInt64(seed + 2)
        _init_normal_tensor(ctx, self.wpe, std, s)
        _init_ones_tensor(ctx, self.lnf_g)
        self.lnf_b.zero_(ctx)
        for l in range(self.cfg.n_layer):
            var base_s = seed + 100 * (l + 1)
            _init_ones_tensor(ctx, self.blocks[l].ln1_g)
            self.blocks[l].ln1_b.zero_(ctx)
            s = UInt64(base_s + 1); _init_normal_tensor(ctx, self.blocks[l].qkv_w, std, s)
            self.blocks[l].qkv_b.zero_(ctx)
            s = UInt64(base_s + 2); _init_normal_tensor(ctx, self.blocks[l].proj_w, std, s)
            self.blocks[l].proj_b.zero_(ctx)
            _init_ones_tensor(ctx, self.blocks[l].ln2_g)
            self.blocks[l].ln2_b.zero_(ctx)
            s = UInt64(base_s + 3); _init_normal_tensor(ctx, self.blocks[l].gate_w, std, s)
            for e in range(self.cfg.n_experts):
                s = UInt64(base_s + 10 + e * 2); _init_normal_tensor(ctx, self.blocks[l].exp_fc_w[e], std, s)
                self.blocks[l].exp_fc_b[e].zero_(ctx)
                s = UInt64(base_s + 11 + e * 2); _init_normal_tensor(ctx, self.blocks[l].exp_proj_w[e], std, s)
                self.blocks[l].exp_proj_b[e].zero_(ctx)

    def forward_loss(mut self, ctx: DeviceContext, tokens: List[Int32], targets: List[Int32]) raises -> Float32:
        var B = self.batch_size
        var T = self.cfg.block_size
        var C = self.cfg.n_embd
        var V = self.cfg.vocab_size
        var nh = self.cfg.n_head
        var hs = C // nh
        var BT = B * T
        var E = self.cfg.n_experts
        var K = self.cfg.top_k

        _upload_int32(ctx, tokens, self.tok_buf)
        _upload_int32(ctx, targets, self.tgt_buf)

        ctx.enqueue_function[_moe_embed_fwd_kernel](
            self.wte.device_buffer, self.wpe.device_buffer,
            self.tok_buf, self.x_embed.device_buffer,
            Int32(BT), Int32(T), Int32(C),
            grid_dim=ceildiv(BT * C, 256), block_dim=256,
        )

        var aux_total = Float32(0.0)
        var att_scale = Float32(1.0) / sqrt(Float32(hs))
        for l in range(self.cfg.n_layer):
            if l == 0:
                ctx.enqueue_copy(self.blocks[l].x_in.device_buffer, self.x_embed.device_buffer)
            else:
                ctx.enqueue_copy(self.blocks[l].x_in.device_buffer, self.blocks[l - 1].out.device_buffer)

            # Pre-LN1 + Causal MHSA
            layernorm_fwd(
                ctx, self.blocks[l].x_in, self.blocks[l].ln1_g, self.blocks[l].ln1_b,
                self.blocks[l].ln1_out, self.blocks[l].ln1_mean, self.blocks[l].ln1_rstd, BT, C,
            )
            matmul_nt(ctx, self.blocks[l].ln1_out, self.blocks[l].qkv_w, self.blocks[l].qkv, BT, 3 * C, C)
            add_bias_fwd(ctx, self.blocks[l].qkv, self.blocks[l].qkv_b, BT, 3 * C)
            ctx.enqueue_function[_qkv_split_kernel](
                self.blocks[l].qkv.device_buffer,
                self.blocks[l].q.device_buffer, self.blocks[l].k.device_buffer, self.blocks[l].v.device_buffer,
                Int32(B), Int32(T), Int32(nh), Int32(hs),
                grid_dim=ceildiv(BT * C, 256), block_dim=256,
            )
            matmul_nt(ctx, self.blocks[l].q, self.blocks[l].k, self.blocks[l].att_scores, T, T, hs, B * nh)
            causal_softmax_fwd(ctx, self.blocks[l].att_scores, self.blocks[l].att_probs, B, nh, T, att_scale)
            matmul_nn(ctx, self.blocks[l].att_probs, self.blocks[l].v, self.blocks[l].att_out_heads, T, hs, T, B * nh)
            ctx.enqueue_function[_heads_merge_kernel](
                self.blocks[l].att_out_heads.device_buffer, self.blocks[l].att_out.device_buffer,
                Int32(B), Int32(T), Int32(nh), Int32(hs),
                grid_dim=ceildiv(BT * C, 256), block_dim=256,
            )
            matmul_nt(ctx, self.blocks[l].att_out, self.blocks[l].proj_w, self.blocks[l].att_proj, BT, C, C)
            add_bias_fwd(ctx, self.blocks[l].att_proj, self.blocks[l].proj_b, BT, C)
            add_into(ctx, self.blocks[l].x_in, self.blocks[l].att_proj, self.blocks[l].resid1)

            # Pre-LN2 + Top-k Sparse MoE FFN
            layernorm_fwd(
                ctx, self.blocks[l].resid1, self.blocks[l].ln2_g, self.blocks[l].ln2_b,
                self.blocks[l].ln2_out, self.blocks[l].ln2_mean, self.blocks[l].ln2_rstd, BT, C,
            )
            matmul_nt(ctx, self.blocks[l].ln2_out, self.blocks[l].gate_w, self.blocks[l].router_logits, BT, E, C)
            ctx.enqueue_function[_moe_topk_router_fwd_kernel](
                self.blocks[l].router_logits.device_buffer,
                self.blocks[l].router_probs.device_buffer,
                self.blocks[l].topk_idx,
                self.blocks[l].topk_w.device_buffer,
                Int32(BT), Int32(E), Int32(K),
                grid_dim=ceildiv(BT, 256), block_dim=256,
            )

            # Compute load-balancing aux loss & upload f_expert
            ctx.synchronize()
            var idx_host = ctx.enqueue_create_host_buffer[DType.int32](BT * K)
            ctx.enqueue_copy(idx_host, self.blocks[l].topk_idx)
            ctx.synchronize()
            var probs_host = self.blocks[l].router_probs.to_host(ctx)

            var counts = List[Float32]()
            var P_mean = List[Float32]()
            for _ in range(E):
                counts.append(Float32(0.0))
                P_mean.append(Float32(0.0))
            for n in range(BT):
                for j in range(K):
                    var e = Int(idx_host[n * K + j])
                    counts[e] = counts[e] + Float32(1.0)
                for e in range(E):
                    P_mean[e] = P_mean[e] + probs_host[n * E + e]
            var f_host = List[Float32]()
            var layer_aux = Float32(0.0)
            for e in range(E):
                var fe = counts[e] / Float32(BT * K)
                var pe = P_mean[e] / Float32(BT)
                f_host.append(fe)
                layer_aux += fe * pe
            var f_tmp = GpuTensor.from_host(ctx, f_host, E)
            ctx.enqueue_copy(self.blocks[l].f_expert.device_buffer, f_tmp.device_buffer)
            aux_total += self.cfg.aux_loss_coeff * Float32(E) * layer_aux

            # Evaluate each expert and pack into exp_outs [E, BT, C]
            for e in range(E):
                matmul_nt(ctx, self.blocks[l].ln2_out, self.blocks[l].exp_fc_w[e], self.blocks[l].exp_h[e], BT, 4 * C, C)
                add_bias_fwd(ctx, self.blocks[l].exp_h[e], self.blocks[l].exp_fc_b[e], BT, 4 * C)
                gelu_fwd(ctx, self.blocks[l].exp_h[e], self.blocks[l].exp_act[e])
                matmul_nt(ctx, self.blocks[l].exp_act[e], self.blocks[l].exp_proj_w[e], self.exp_tmp, BT, C, 4 * C)
                add_bias_fwd(ctx, self.exp_tmp, self.blocks[l].exp_proj_b[e], BT, C)
                ctx.enqueue_function[_copy_to_slot_kernel](
                    self.exp_tmp.device_buffer,
                    self.blocks[l].exp_outs.device_buffer,
                    Int32(e * BT * C),
                    Int32(BT * C),
                    grid_dim=ceildiv(BT * C, 256), block_dim=256,
                )

            ctx.enqueue_function[_moe_combine_fwd_kernel](
                self.blocks[l].exp_outs.device_buffer,
                self.blocks[l].topk_idx,
                self.blocks[l].topk_w.device_buffer,
                self.blocks[l].moe_out.device_buffer,
                Int32(BT), Int32(C), Int32(K),
                grid_dim=ceildiv(BT * C, 256), block_dim=256,
            )
            add_into(ctx, self.blocks[l].resid1, self.blocks[l].moe_out, self.blocks[l].out)

        layernorm_fwd(
            ctx, self.blocks[self.cfg.n_layer - 1].out, self.lnf_g, self.lnf_b,
            self.lnf_out, self.lnf_mean, self.lnf_rstd, BT, C,
        )
        matmul_nt(ctx, self.lnf_out, self.wte, self.logits, BT, V, C)
        var ce_loss = cross_entropy_fwd_bwd_inplace(ctx, self.logits, self.tgt_buf, B, T, V)
        return ce_loss + aux_total

    def zero_grad(mut self, ctx: DeviceContext) raises:
        self.d_wte.zero_(ctx)
        self.d_wpe.zero_(ctx)
        self.d_lnf_g.zero_(ctx)
        self.d_lnf_b.zero_(ctx)
        for l in range(self.cfg.n_layer):
            self.blocks[l].d_ln1_g.zero_(ctx)
            self.blocks[l].d_ln1_b.zero_(ctx)
            self.blocks[l].d_qkv_w.zero_(ctx)
            self.blocks[l].d_qkv_b.zero_(ctx)
            self.blocks[l].d_proj_w.zero_(ctx)
            self.blocks[l].d_proj_b.zero_(ctx)
            self.blocks[l].d_ln2_g.zero_(ctx)
            self.blocks[l].d_ln2_b.zero_(ctx)
            self.blocks[l].d_gate_w.zero_(ctx)
            for e in range(self.cfg.n_experts):
                self.blocks[l].d_exp_fc_w[e].zero_(ctx)
                self.blocks[l].d_exp_fc_b[e].zero_(ctx)
                self.blocks[l].d_exp_proj_w[e].zero_(ctx)
                self.blocks[l].d_exp_proj_b[e].zero_(ctx)

    def backward(mut self, ctx: DeviceContext, tokens: List[Int32]) raises:
        var B = self.batch_size
        var T = self.cfg.block_size
        var C = self.cfg.n_embd
        var V = self.cfg.vocab_size
        var nh = self.cfg.n_head
        var hs = C // nh
        var BT = B * T
        var E = self.cfg.n_experts
        var K = self.cfg.top_k
        var att_scale = Float32(1.0) / sqrt(Float32(hs))

        self.zero_grad(ctx)
        _upload_int32(ctx, tokens, self.tok_buf)

        matmul_nn(ctx, self.logits, self.wte, self.d_ln_out, BT, C, V)
        matmul_tn(ctx, self.logits, self.lnf_out, self.d_wte, V, C, BT)

        layernorm_bwd(
            ctx, self.d_ln_out, self.blocks[self.cfg.n_layer - 1].out,
            self.lnf_g, self.lnf_mean, self.lnf_rstd,
            self.dx, self.d_lnf_g, self.d_lnf_b, BT, C,
        )

        for l in range(self.cfg.n_layer - 1, -1, -1):
            # MoE combine backward
            ctx.enqueue_function[_moe_combine_bwd_expert_kernel](
                self.dx.device_buffer,
                self.blocks[l].topk_idx,
                self.blocks[l].topk_w.device_buffer,
                self.blocks[l].d_exp_outs.device_buffer,
                Int32(BT), Int32(C), Int32(E), Int32(K),
                grid_dim=ceildiv(BT * C, 256), block_dim=256,
            )
            ctx.enqueue_function[_moe_router_bwd_kernel](
                self.dx.device_buffer,
                self.blocks[l].exp_outs.device_buffer,
                self.blocks[l].router_probs.device_buffer,
                self.blocks[l].topk_idx,
                self.blocks[l].topk_w.device_buffer,
                self.blocks[l].f_expert.device_buffer,
                self.d_router_logits.device_buffer,
                Int32(BT), Int32(C), Int32(E), Int32(K),
                self.cfg.aux_loss_coeff,
                grid_dim=ceildiv(BT, 256), block_dim=256,
            )

            # Router linear backward -> d_gate_w, d_ln_out
            matmul_nn(ctx, self.d_router_logits, self.blocks[l].gate_w, self.d_ln_out, BT, C, E)
            matmul_tn(ctx, self.d_router_logits, self.blocks[l].ln2_out, self.blocks[l].d_gate_w, E, C, BT)

            # Experts backward (accumulate into d_ln_out)
            for e in range(E):
                ctx.enqueue_function[_copy_from_slot_kernel](
                    self.blocks[l].d_exp_outs.device_buffer,
                    self.exp_tmp.device_buffer,
                    Int32(e * BT * C),
                    Int32(BT * C),
                    grid_dim=ceildiv(BT * C, 256), block_dim=256,
                )
                add_bias_bwd(ctx, self.exp_tmp, self.blocks[l].d_exp_proj_b[e], BT, C)
                matmul_nn(ctx, self.exp_tmp, self.blocks[l].exp_proj_w[e], self.d_mlp_act, BT, 4 * C, C)
                matmul_tn(ctx, self.exp_tmp, self.blocks[l].exp_act[e], self.blocks[l].d_exp_proj_w[e], C, 4 * C, BT)
                gelu_bwd(ctx, self.blocks[l].exp_h[e], self.d_mlp_act, self.d_mlp_h)
                add_bias_bwd(ctx, self.d_mlp_h, self.blocks[l].d_exp_fc_b[e], BT, 4 * C)
                matmul_nn(ctx, self.d_mlp_h, self.blocks[l].exp_fc_w[e], self.d_exp_x, BT, C, 4 * C)
                matmul_tn(ctx, self.d_mlp_h, self.blocks[l].ln2_out, self.blocks[l].d_exp_fc_w[e], 4 * C, C, BT)
                add_inplace(ctx, self.d_ln_out, self.d_exp_x)

            # LN2 backward + residual
            layernorm_bwd(
                ctx, self.d_ln_out, self.blocks[l].resid1,
                self.blocks[l].ln2_g, self.blocks[l].ln2_mean, self.blocks[l].ln2_rstd,
                self.d_exp_x, self.blocks[l].d_ln2_g, self.blocks[l].d_ln2_b, BT, C,
            )
            add_inplace(ctx, self.dx, self.d_exp_x)

            # Attention backward
            add_bias_bwd(ctx, self.dx, self.blocks[l].d_proj_b, BT, C)
            matmul_nn(ctx, self.dx, self.blocks[l].proj_w, self.d_ln_out, BT, C, C)
            matmul_tn(ctx, self.dx, self.blocks[l].att_out, self.blocks[l].d_proj_w, C, C, BT)
            ctx.enqueue_function[_heads_split_kernel](
                self.d_ln_out.device_buffer, self.d_att_heads.device_buffer,
                Int32(B), Int32(T), Int32(nh), Int32(hs),
                grid_dim=ceildiv(BT * C, 256), block_dim=256,
            )
            matmul_nt(ctx, self.d_att_heads, self.blocks[l].v, self.d_att_probs, T, T, hs, B * nh)
            matmul_tn(ctx, self.blocks[l].att_probs, self.d_att_heads, self.d_v, T, hs, T, B * nh)
            causal_softmax_bwd(ctx, self.d_att_probs, self.blocks[l].att_probs, self.d_att_scores, B, nh, T, att_scale)
            matmul_nn(ctx, self.d_att_scores, self.blocks[l].k, self.d_q, T, hs, T, B * nh)
            matmul_tn(ctx, self.d_att_scores, self.blocks[l].q, self.d_k, T, hs, T, B * nh)
            ctx.enqueue_function[_qkv_merge_grad_kernel](
                self.d_q.device_buffer, self.d_k.device_buffer, self.d_v.device_buffer, self.d_qkv.device_buffer,
                Int32(B), Int32(T), Int32(nh), Int32(hs),
                grid_dim=ceildiv(BT * C, 256), block_dim=256,
            )
            add_bias_bwd(ctx, self.d_qkv, self.blocks[l].d_qkv_b, BT, 3 * C)
            matmul_nn(ctx, self.d_qkv, self.blocks[l].qkv_w, self.d_ln_out, BT, C, 3 * C)
            matmul_tn(ctx, self.d_qkv, self.blocks[l].ln1_out, self.blocks[l].d_qkv_w, 3 * C, C, BT)

            layernorm_bwd(
                ctx, self.d_ln_out, self.blocks[l].x_in,
                self.blocks[l].ln1_g, self.blocks[l].ln1_mean, self.blocks[l].ln1_rstd,
                self.d_exp_x, self.blocks[l].d_ln1_g, self.blocks[l].d_ln1_b, BT, C,
            )
            add_inplace(ctx, self.dx, self.d_exp_x)

        ctx.enqueue_function[_moe_embed_bwd_kernel](
            self.dx.device_buffer, self.tok_buf,
            self.d_wte.device_buffer, self.d_wpe.device_buffer,
            Int32(B), Int32(T), Int32(C),
            grid_dim=ceildiv(C, 256), block_dim=256,
        )


def step_moe_adamw(
    ctx: DeviceContext,
    mut m: MoELM,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    step: Int,
) raises:
    adamw_step(ctx, m.wte, m.d_wte, m.m_wte, m.v_wte, lr, beta1, beta2, eps, weight_decay, step)
    adamw_step(ctx, m.wpe, m.d_wpe, m.m_wpe, m.v_wpe, lr, beta1, beta2, eps, weight_decay, step)
    adamw_step(ctx, m.lnf_g, m.d_lnf_g, m.m_lnf_g, m.v_lnf_g, lr, beta1, beta2, eps, Float32(0.0), step)
    adamw_step(ctx, m.lnf_b, m.d_lnf_b, m.m_lnf_b, m.v_lnf_b, lr, beta1, beta2, eps, Float32(0.0), step)
    for l in range(m.cfg.n_layer):
        adamw_step(ctx, m.blocks[l].ln1_g, m.blocks[l].d_ln1_g, m.blocks[l].m_ln1_g, m.blocks[l].v_ln1_g, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].ln1_b, m.blocks[l].d_ln1_b, m.blocks[l].m_ln1_b, m.blocks[l].v_ln1_b, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].qkv_w, m.blocks[l].d_qkv_w, m.blocks[l].m_qkv_w, m.blocks[l].v_qkv_w, lr, beta1, beta2, eps, weight_decay, step)
        adamw_step(ctx, m.blocks[l].qkv_b, m.blocks[l].d_qkv_b, m.blocks[l].m_qkv_b, m.blocks[l].v_qkv_b, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].proj_w, m.blocks[l].d_proj_w, m.blocks[l].m_proj_w, m.blocks[l].v_proj_w, lr, beta1, beta2, eps, weight_decay, step)
        adamw_step(ctx, m.blocks[l].proj_b, m.blocks[l].d_proj_b, m.blocks[l].m_proj_b, m.blocks[l].v_proj_b, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].ln2_g, m.blocks[l].d_ln2_g, m.blocks[l].m_ln2_g, m.blocks[l].v_ln2_g, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].ln2_b, m.blocks[l].d_ln2_b, m.blocks[l].m_ln2_b, m.blocks[l].v_ln2_b, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].gate_w, m.blocks[l].d_gate_w, m.blocks[l].m_gate_w, m.blocks[l].v_gate_w, lr, beta1, beta2, eps, weight_decay, step)
        for e in range(m.cfg.n_experts):
            adamw_step(ctx, m.blocks[l].exp_fc_w[e], m.blocks[l].d_exp_fc_w[e], m.blocks[l].m_exp_fc_w[e], m.blocks[l].v_exp_fc_w[e], lr, beta1, beta2, eps, weight_decay, step)
            adamw_step(ctx, m.blocks[l].exp_fc_b[e], m.blocks[l].d_exp_fc_b[e], m.blocks[l].m_exp_fc_b[e], m.blocks[l].v_exp_fc_b[e], lr, beta1, beta2, eps, Float32(0.0), step)
            adamw_step(ctx, m.blocks[l].exp_proj_w[e], m.blocks[l].d_exp_proj_w[e], m.blocks[l].m_exp_proj_w[e], m.blocks[l].v_exp_proj_w[e], lr, beta1, beta2, eps, weight_decay, step)
            adamw_step(ctx, m.blocks[l].exp_proj_b[e], m.blocks[l].d_exp_proj_b[e], m.blocks[l].m_exp_proj_b[e], m.blocks[l].v_exp_proj_b[e], lr, beta1, beta2, eps, Float32(0.0), step)
