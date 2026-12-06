"""Diffusion Transformer (DiT) with AdaLN-Zero on Apple Silicon Metal GPU (Peebles & Xie 2022, arXiv:2212.09748)."""

from std.math import ceildiv, cos, exp, log, sin, sqrt
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from nanogpt.config import TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import (
    _init_normal_tensor,
    _init_ones_tensor,
    _qkv_split_kernel,
    _qkv_merge_grad_kernel,
    _heads_merge_kernel,
    _heads_split_kernel,
)
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn
from nanogpt.kernels.elementwise import add_into, add_inplace, add_bias_fwd, add_bias_bwd, gelu_fwd, gelu_bwd
from nanogpt.kernels.layernorm import layernorm_fwd, layernorm_bwd
from nanogpt.kernels.attention import softmax_fwd, softmax_bwd
from nanogpt.kernels.patch_embed import patchify_fwd, patchify_bwd
from nanogpt.kernels.optimizer import adamw_step

comptime DIT_BLOCK = 256


def _add_pos_fwd_kernel(
    proj: Pointer[Float32, ImmutAnyOrigin],
    pos: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var n_i = Int(N)
    var c_i = Int(C)
    if gid < Int(B) * n_i * c_i:
        var nc = gid % (n_i * c_i)
        out_ptr[unsafe_offset=gid] = proj[unsafe_offset=gid] + pos[unsafe_offset=nc]


def _add_pos_bwd_kernel(
    dseq: Pointer[Float32, ImmutAnyOrigin],
    dpos: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
):
    var nc = Int(block_idx.x * block_dim.x + thread_idx.x)
    var nc_i = Int(N) * Int(C)
    if nc < nc_i:
        var acc = Float32(0.0)
        for b in range(Int(B)):
            acc += dseq[unsafe_offset = b * nc_i + nc]
        dpos[unsafe_offset=nc] = dpos[unsafe_offset=nc] + acc


def _silu_fwd_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        var v = x[unsafe_offset=idx]
        var sig = Float32(1.0) / (Float32(1.0) + exp(-v))
        out_ptr[unsafe_offset=idx] = v * sig


def _silu_bwd_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    dout: Pointer[Float32, ImmutAnyOrigin],
    dx: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        var v = x[unsafe_offset=idx]
        var sig = Float32(1.0) / (Float32(1.0) + exp(-v))
        var d_silu = sig * (Float32(1.0) + v * (Float32(1.0) - sig))
        dx[unsafe_offset=idx] = dout[unsafe_offset=idx] * d_silu


def _adaln_mod_fwd_kernel(
    ln_out: Pointer[Float32, ImmutAnyOrigin],
    ada: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
    slot_offset: Int32,  # 0 for MSA (shift=0, scale=1), 3 for MLP (shift=3, scale=4)
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var n_i = Int(N)
    var c_i = Int(C)
    if gid < Int(B) * n_i * c_i:
        var c = gid % c_i
        var b = gid // (n_i * c_i)
        var s_off = Int(slot_offset)
        var shift = ada[unsafe_offset = (b * 6 + s_off) * c_i + c]
        var scale = ada[unsafe_offset = (b * 6 + s_off + 1) * c_i + c]
        out_ptr[unsafe_offset=gid] = ln_out[unsafe_offset=gid] * (Float32(1.0) + scale) + shift


def _adaln_mod_bwd_dx_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    ada: Pointer[Float32, ImmutAnyOrigin],
    dln: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
    slot_offset: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var n_i = Int(N)
    var c_i = Int(C)
    if gid < Int(B) * n_i * c_i:
        var c = gid % c_i
        var b = gid // (n_i * c_i)
        var scale = ada[unsafe_offset = (b * 6 + Int(slot_offset) + 1) * c_i + c]
        dln[unsafe_offset=gid] = dout[unsafe_offset=gid] * (Float32(1.0) + scale)


def _adaln_mod_bwd_params_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    ln_out: Pointer[Float32, ImmutAnyOrigin],
    d_ada: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
    slot_offset: Int32,
):
    var bc = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var n_i = Int(N)
    var c_i = Int(C)
    if bc < b_i * c_i:
        var c = bc % c_i
        var b = bc // c_i
        var d_shift = Float32(0.0)
        var d_scale = Float32(0.0)
        for n in range(n_i):
            var idx = (b * n_i + n) * c_i + c
            var g = dout[unsafe_offset=idx]
            d_shift += g
            d_scale += g * ln_out[unsafe_offset=idx]
        var s_off = Int(slot_offset)
        d_ada[unsafe_offset = (b * 6 + s_off) * c_i + c] = d_shift
        d_ada[unsafe_offset = (b * 6 + s_off + 1) * c_i + c] = d_scale


def _adaln_gate_res_fwd_kernel(
    res: Pointer[Float32, ImmutAnyOrigin],
    sub: Pointer[Float32, ImmutAnyOrigin],
    ada: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
    gate_slot: Int32,  # 2 for MSA, 5 for MLP
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var n_i = Int(N)
    var c_i = Int(C)
    if gid < Int(B) * n_i * c_i:
        var c = gid % c_i
        var b = gid // (n_i * c_i)
        var gate = ada[unsafe_offset = (b * 6 + Int(gate_slot)) * c_i + c]
        out_ptr[unsafe_offset=gid] = res[unsafe_offset=gid] + gate * sub[unsafe_offset=gid]


def _adaln_gate_bwd_sub_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    ada: Pointer[Float32, ImmutAnyOrigin],
    dsub: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
    gate_slot: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var n_i = Int(N)
    var c_i = Int(C)
    if gid < Int(B) * n_i * c_i:
        var c = gid % c_i
        var b = gid // (n_i * c_i)
        var gate = ada[unsafe_offset = (b * 6 + Int(gate_slot)) * c_i + c]
        dsub[unsafe_offset=gid] = dout[unsafe_offset=gid] * gate


def _adaln_gate_bwd_param_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    sub: Pointer[Float32, ImmutAnyOrigin],
    d_ada: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
    gate_slot: Int32,
):
    var bc = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var n_i = Int(N)
    var c_i = Int(C)
    if bc < b_i * c_i:
        var c = bc % c_i
        var b = bc // c_i
        var d_gate = Float32(0.0)
        for n in range(n_i):
            var idx = (b * n_i + n) * c_i + c
            d_gate += dout[unsafe_offset=idx] * sub[unsafe_offset=idx]
        d_ada[unsafe_offset = (b * 6 + Int(gate_slot)) * c_i + c] = d_gate


def _mse_fwd_bwd_kernel(
    pred: Pointer[Float32, ImmutAnyOrigin],
    target: Pointer[Float32, ImmutAnyOrigin],
    dpred: Pointer[Float32, MutAnyOrigin],
    losses: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    var n_i = Int(n)
    if idx < n_i:
        var diff = pred[unsafe_offset=idx] - target[unsafe_offset=idx]
        losses[unsafe_offset=idx] = diff * diff
        dpred[unsafe_offset=idx] = Float32(2.0) * diff / Float32(n_i)


struct DiTConfig(Copyable, Movable):
    var img_size: Int
    var patch_size: Int
    var in_chans: Int
    var num_classes: Int
    var n_layer: Int
    var n_head: Int
    var n_embd: Int

    def __init__(
        out self,
        img_size: Int = 32,
        patch_size: Int = 4,
        in_chans: Int = 3,
        num_classes: Int = 10,
        n_layer: Int = 4,
        n_head: Int = 4,
        n_embd: Int = 128,
    ):
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.num_classes = num_classes
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd

    def num_patches(self) -> Int:
        var g = self.img_size // self.patch_size
        return g * g

    def patch_dim(self) -> Int:
        return self.patch_size * self.patch_size * self.in_chans


struct DiTBlockTensors(Movable):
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
    var ada_w: GpuTensor
    var ada_b: GpuTensor

    def __init__(
        out self,
        var ln1_w: GpuTensor, var ln1_b: GpuTensor,
        var c_attn_w: GpuTensor, var c_attn_b: GpuTensor,
        var c_proj_w: GpuTensor, var c_proj_b: GpuTensor,
        var ln2_w: GpuTensor, var ln2_b: GpuTensor,
        var mlp_fc_w: GpuTensor, var mlp_fc_b: GpuTensor,
        var mlp_proj_w: GpuTensor, var mlp_proj_b: GpuTensor,
        var ada_w: GpuTensor, var ada_b: GpuTensor,
    ):
        self.ln1_w = ln1_w^; self.ln1_b = ln1_b^
        self.c_attn_w = c_attn_w^; self.c_attn_b = c_attn_b^
        self.c_proj_w = c_proj_w^; self.c_proj_b = c_proj_b^
        self.ln2_w = ln2_w^; self.ln2_b = ln2_b^
        self.mlp_fc_w = mlp_fc_w^; self.mlp_fc_b = mlp_fc_b^
        self.mlp_proj_w = mlp_proj_w^; self.mlp_proj_b = mlp_proj_b^
        self.ada_w = ada_w^; self.ada_b = ada_b^

    @staticmethod
    def zeros(ctx: DeviceContext, C: Int) raises -> DiTBlockTensors:
        return DiTBlockTensors(
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, 3 * C, C), GpuTensor.zeros(ctx, 3 * C),
            GpuTensor.zeros(ctx, C, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, 4 * C, C), GpuTensor.zeros(ctx, 4 * C),
            GpuTensor.zeros(ctx, C, 4 * C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, 6 * C, C), GpuTensor.zeros(ctx, 6 * C),
        )


struct DiTParams(Movable):
    var patch_w: GpuTensor
    var patch_b: GpuTensor
    var pos_embed: GpuTensor
    var t_w: GpuTensor
    var t_b: GpuTensor
    var y_emb: GpuTensor
    var blocks: List[DiTBlockTensors]
    var ln_f_w: GpuTensor
    var ln_f_b: GpuTensor
    var out_w: GpuTensor
    var out_b: GpuTensor

    def __init__(
        out self,
        var patch_w: GpuTensor, var patch_b: GpuTensor, var pos_embed: GpuTensor,
        var t_w: GpuTensor, var t_b: GpuTensor, var y_emb: GpuTensor,
        var blocks: List[DiTBlockTensors],
        var ln_f_w: GpuTensor, var ln_f_b: GpuTensor,
        var out_w: GpuTensor, var out_b: GpuTensor,
    ):
        self.patch_w = patch_w^; self.patch_b = patch_b^; self.pos_embed = pos_embed^
        self.t_w = t_w^; self.t_b = t_b^; self.y_emb = y_emb^
        self.blocks = blocks^
        self.ln_f_w = ln_f_w^; self.ln_f_b = ln_f_b^
        self.out_w = out_w^; self.out_b = out_b^

    @staticmethod
    def zeros(ctx: DeviceContext, cfg: DiTConfig) raises -> DiTParams:
        var C = cfg.n_embd
        var blocks = List[DiTBlockTensors]()
        for _ in range(cfg.n_layer):
            blocks.append(DiTBlockTensors.zeros(ctx, C))
        return DiTParams(
            GpuTensor.zeros(ctx, C, cfg.patch_dim()), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, cfg.num_patches(), C),
            GpuTensor.zeros(ctx, C, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, cfg.num_classes, C),
            blocks^,
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, cfg.patch_dim(), C), GpuTensor.zeros(ctx, cfg.patch_dim()),
        )


struct DiTBlockAct(Movable):
    var ada: GpuTensor
    var ln1_raw: GpuTensor
    var ln1_mean: GpuTensor
    var ln1_rstd: GpuTensor
    var ln1_mod: GpuTensor
    var q: GpuTensor
    var k: GpuTensor
    var v: GpuTensor
    var att_probs: GpuTensor
    var att_out: GpuTensor
    var proj_out: GpuTensor
    var res1: GpuTensor
    var ln2_raw: GpuTensor
    var ln2_mean: GpuTensor
    var ln2_rstd: GpuTensor
    var ln2_mod: GpuTensor
    var mlp_fc: GpuTensor
    var mlp_gelu: GpuTensor
    var mlp_proj: GpuTensor
    var res2: GpuTensor

    def __init__(
        out self,
        var ada: GpuTensor,
        var ln1_raw: GpuTensor, var ln1_mean: GpuTensor, var ln1_rstd: GpuTensor, var ln1_mod: GpuTensor,
        var q: GpuTensor, var k: GpuTensor, var v: GpuTensor,
        var att_probs: GpuTensor, var att_out: GpuTensor, var proj_out: GpuTensor, var res1: GpuTensor,
        var ln2_raw: GpuTensor, var ln2_mean: GpuTensor, var ln2_rstd: GpuTensor, var ln2_mod: GpuTensor,
        var mlp_fc: GpuTensor, var mlp_gelu: GpuTensor, var mlp_proj: GpuTensor, var res2: GpuTensor,
    ):
        self.ada = ada^; self.ln1_raw = ln1_raw^; self.ln1_mean = ln1_mean^; self.ln1_rstd = ln1_rstd^; self.ln1_mod = ln1_mod^
        self.q = q^; self.k = k^; self.v = v^
        self.att_probs = att_probs^; self.att_out = att_out^; self.proj_out = proj_out^; self.res1 = res1^
        self.ln2_raw = ln2_raw^; self.ln2_mean = ln2_mean^; self.ln2_rstd = ln2_rstd^; self.ln2_mod = ln2_mod^
        self.mlp_fc = mlp_fc^; self.mlp_gelu = mlp_gelu^; self.mlp_proj = mlp_proj^; self.res2 = res2^

    @staticmethod
    def zeros(ctx: DeviceContext, B: Int, cfg: DiTConfig) raises -> DiTBlockAct:
        var N = cfg.num_patches(); var BN = B * N; var C = cfg.n_embd
        var H = cfg.n_head; var hs = C // H
        return DiTBlockAct(
            GpuTensor.zeros(ctx, B, 6 * C),
            GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN), GpuTensor.zeros(ctx, BN), GpuTensor.zeros(ctx, BN, C),
            GpuTensor.zeros(ctx, B * H, N, hs), GpuTensor.zeros(ctx, B * H, N, hs), GpuTensor.zeros(ctx, B * H, N, hs),
            GpuTensor.zeros(ctx, B * H, N, N), GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN, C),
            GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN), GpuTensor.zeros(ctx, BN), GpuTensor.zeros(ctx, BN, C),
            GpuTensor.zeros(ctx, BN, 4 * C), GpuTensor.zeros(ctx, BN, 4 * C), GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN, C),
        )


struct DiT(Movable):
    var config: DiTConfig
    var batch_size: Int
    var params: DiTParams
    var grads: DiTParams
    var opt_m: DiTParams
    var opt_v: DiTParams
    var x_t_gpu: GpuTensor
    var eps_tgt_gpu: GpuTensor
    var t_sin: GpuTensor
    var cond_raw: GpuTensor
    var cond_silu: GpuTensor
    var patches: GpuTensor
    var patch_proj: GpuTensor
    var x_emb: GpuTensor
    var acts: List[DiTBlockAct]
    var ln_f_out: GpuTensor
    var ln_f_mean: GpuTensor
    var ln_f_rstd: GpuTensor
    var out_patches: GpuTensor
    var pred_eps: GpuTensor
    var d_pred: GpuTensor
    var d_out_patches: GpuTensor
    var d_res: GpuTensor
    var d_res_tmp: GpuTensor
    var d_ln: GpuTensor
    var d_ada: GpuTensor
    var d_cond_silu: GpuTensor
    var d_cond_raw: GpuTensor
    var d_mlp_fc: GpuTensor
    var d_mlp_gelu: GpuTensor
    var d_qkv: GpuTensor
    var d_q: GpuTensor
    var d_k: GpuTensor
    var d_v: GpuTensor
    var d_att_scores: GpuTensor
    var d_att_probs: GpuTensor
    var d_att_heads: GpuTensor
    var d_att_out: GpuTensor
    var y_cls_last: List[Int32]

    def __init__(
        out self, config: DiTConfig, batch_size: Int,
        var params: DiTParams, var grads: DiTParams,
        var opt_m: DiTParams, var opt_v: DiTParams,
        var x_t_gpu: GpuTensor, var eps_tgt_gpu: GpuTensor,
        var t_sin: GpuTensor, var cond_raw: GpuTensor, var cond_silu: GpuTensor,
        var patches: GpuTensor, var patch_proj: GpuTensor, var x_emb: GpuTensor,
        var acts: List[DiTBlockAct],
        var ln_f_out: GpuTensor, var ln_f_mean: GpuTensor, var ln_f_rstd: GpuTensor,
        var out_patches: GpuTensor, var pred_eps: GpuTensor,
        var d_pred: GpuTensor, var d_out_patches: GpuTensor,
        var d_res: GpuTensor, var d_res_tmp: GpuTensor, var d_ln: GpuTensor,
        var d_ada: GpuTensor, var d_cond_silu: GpuTensor, var d_cond_raw: GpuTensor,
        var d_mlp_fc: GpuTensor, var d_mlp_gelu: GpuTensor,
        var d_qkv: GpuTensor, var d_q: GpuTensor, var d_k: GpuTensor, var d_v: GpuTensor,
        var d_att_scores: GpuTensor, var d_att_probs: GpuTensor,
        var d_att_heads: GpuTensor, var d_att_out: GpuTensor,
    ):
        self.config = config.copy(); self.batch_size = batch_size
        self.params = params^; self.grads = grads^; self.opt_m = opt_m^; self.opt_v = opt_v^
        self.x_t_gpu = x_t_gpu^; self.eps_tgt_gpu = eps_tgt_gpu^
        self.t_sin = t_sin^; self.cond_raw = cond_raw^; self.cond_silu = cond_silu^
        self.patches = patches^; self.patch_proj = patch_proj^; self.x_emb = x_emb^
        self.acts = acts^
        self.ln_f_out = ln_f_out^; self.ln_f_mean = ln_f_mean^; self.ln_f_rstd = ln_f_rstd^
        self.out_patches = out_patches^; self.pred_eps = pred_eps^
        self.d_pred = d_pred^; self.d_out_patches = d_out_patches^
        self.d_res = d_res^; self.d_res_tmp = d_res_tmp^; self.d_ln = d_ln^
        self.d_ada = d_ada^; self.d_cond_silu = d_cond_silu^; self.d_cond_raw = d_cond_raw^
        self.d_mlp_fc = d_mlp_fc^; self.d_mlp_gelu = d_mlp_gelu^
        self.d_qkv = d_qkv^; self.d_q = d_q^; self.d_k = d_k^; self.d_v = d_v^
        self.d_att_scores = d_att_scores^; self.d_att_probs = d_att_probs^
        self.d_att_heads = d_att_heads^; self.d_att_out = d_att_out^
        self.y_cls_last = List[Int32]()

    @staticmethod
    def create(ctx: DeviceContext, config: DiTConfig, batch_size: Int) raises -> DiT:
        var B = batch_size; var N = config.num_patches(); var BN = B * N
        var C = config.n_embd; var H = config.n_head; var hs = C // H; var pd = config.patch_dim()
        var acts = List[DiTBlockAct]()
        for _ in range(config.n_layer):
            acts.append(DiTBlockAct.zeros(ctx, B, config))
        return DiT(
            config, batch_size,
            DiTParams.zeros(ctx, config), DiTParams.zeros(ctx, config),
            DiTParams.zeros(ctx, config), DiTParams.zeros(ctx, config),
            GpuTensor.zeros(ctx, B, config.img_size, config.img_size, config.in_chans),
            GpuTensor.zeros(ctx, B, config.img_size, config.img_size, config.in_chans),
            GpuTensor.zeros(ctx, B, C), GpuTensor.zeros(ctx, B, C), GpuTensor.zeros(ctx, B, C),
            GpuTensor.zeros(ctx, BN, pd), GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN, C),
            acts^,
            GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN), GpuTensor.zeros(ctx, BN),
            GpuTensor.zeros(ctx, BN, pd),
            GpuTensor.zeros(ctx, B, config.img_size, config.img_size, config.in_chans),
            GpuTensor.zeros(ctx, B, config.img_size, config.img_size, config.in_chans),
            GpuTensor.zeros(ctx, BN, pd),
            GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN, C),
            GpuTensor.zeros(ctx, B, 6 * C), GpuTensor.zeros(ctx, B, C), GpuTensor.zeros(ctx, B, C),
            GpuTensor.zeros(ctx, BN, 4 * C), GpuTensor.zeros(ctx, BN, 4 * C),
            GpuTensor.zeros(ctx, BN, 3 * C),
            GpuTensor.zeros(ctx, B * H, N, hs), GpuTensor.zeros(ctx, B * H, N, hs), GpuTensor.zeros(ctx, B * H, N, hs),
            GpuTensor.zeros(ctx, B * H, N, N), GpuTensor.zeros(ctx, B * H, N, N),
            GpuTensor.zeros(ctx, B * H, N, hs), GpuTensor.zeros(ctx, BN, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: UInt64) raises:
        var s = seed; var std = Float32(0.02)
        _init_normal_tensor(ctx, self.params.patch_w, std, s); self.params.patch_b.zero_(ctx)
        _init_normal_tensor(ctx, self.params.pos_embed, std, s)
        _init_normal_tensor(ctx, self.params.t_w, std, s); self.params.t_b.zero_(ctx)
        _init_normal_tensor(ctx, self.params.y_emb, std, s)
        _init_ones_tensor(ctx, self.params.ln_f_w); self.params.ln_f_b.zero_(ctx)
        self.params.out_w.zero_(ctx); self.params.out_b.zero_(ctx)
        for l in range(self.config.n_layer):
            _init_ones_tensor(ctx, self.params.blocks[l].ln1_w); self.params.blocks[l].ln1_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].c_attn_w, std, s); self.params.blocks[l].c_attn_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].c_proj_w, std, s); self.params.blocks[l].c_proj_b.zero_(ctx)
            _init_ones_tensor(ctx, self.params.blocks[l].ln2_w); self.params.blocks[l].ln2_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].mlp_fc_w, std, s); self.params.blocks[l].mlp_fc_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].mlp_proj_w, std, s); self.params.blocks[l].mlp_proj_b.zero_(ctx)
            # AdaLN-Zero: ada_w initialized small or zero; use small std so finite-diff on ada_w is non-trivial
            _init_normal_tensor(ctx, self.params.blocks[l].ada_w, Float32(0.01), s)
            self.params.blocks[l].ada_b.zero_(ctx)

    def zero_grad(mut self, ctx: DeviceContext) raises:
        self.grads.patch_w.zero_(ctx); self.grads.patch_b.zero_(ctx); self.grads.pos_embed.zero_(ctx)
        self.grads.t_w.zero_(ctx); self.grads.t_b.zero_(ctx); self.grads.y_emb.zero_(ctx)
        self.grads.ln_f_w.zero_(ctx); self.grads.ln_f_b.zero_(ctx)
        self.grads.out_w.zero_(ctx); self.grads.out_b.zero_(ctx)
        for l in range(self.config.n_layer):
            self.grads.blocks[l].ln1_w.zero_(ctx); self.grads.blocks[l].ln1_b.zero_(ctx)
            self.grads.blocks[l].c_attn_w.zero_(ctx); self.grads.blocks[l].c_attn_b.zero_(ctx)
            self.grads.blocks[l].c_proj_w.zero_(ctx); self.grads.blocks[l].c_proj_b.zero_(ctx)
            self.grads.blocks[l].ln2_w.zero_(ctx); self.grads.blocks[l].ln2_b.zero_(ctx)
            self.grads.blocks[l].mlp_fc_w.zero_(ctx); self.grads.blocks[l].mlp_fc_b.zero_(ctx)
            self.grads.blocks[l].mlp_proj_w.zero_(ctx); self.grads.blocks[l].mlp_proj_b.zero_(ctx)
            self.grads.blocks[l].ada_w.zero_(ctx); self.grads.blocks[l].ada_b.zero_(ctx)

    def forward(
        mut self, ctx: DeviceContext, x_t: List[Float32], t_steps: List[Int32], y_cls: List[Int32], eps_tgt: List[Float32]
    ) raises -> Float32:
        var B = self.batch_size; var N = self.config.num_patches(); var BN = B * N
        var C = self.config.n_embd; var H = self.config.n_head; var hs = C // H; var pd = self.config.patch_dim()
        var scale = Float32(1.0) / sqrt(Float32(hs))
        self.y_cls_last = y_cls.copy()

        var hx = GpuTensor.from_host(ctx, x_t, B, self.config.img_size, self.config.img_size, self.config.in_chans)
        ctx.enqueue_copy(self.x_t_gpu.device_buffer, hx.device_buffer)
        var he = GpuTensor.from_host(ctx, eps_tgt, B, self.config.img_size, self.config.img_size, self.config.in_chans)
        ctx.enqueue_copy(self.eps_tgt_gpu.device_buffer, he.device_buffer)

        # Sinusoidal timestep embedding + class embedding
        var half = C // 2
        var ts_h = List[Float32](capacity=B * C)
        for b in range(B):
            var tv = Float32(t_steps[b])
            for i in range(half):
                var freq = exp(-log(Float32(10000.0)) * Float32(i) / Float32(half))
                ts_h.append(sin(tv * freq))
            for i in range(half):
                var freq = exp(-log(Float32(10000.0)) * Float32(i) / Float32(half))
                ts_h.append(cos(tv * freq))
        var ts_tmp = GpuTensor.from_host(ctx, ts_h, B, C)
        ctx.enqueue_copy(self.t_sin.device_buffer, ts_tmp.device_buffer)

        var y_emb_h = self.params.y_emb.to_host(ctx)
        var y_sel_h = List[Float32](capacity=B * C)
        for b in range(B):
            var cls_id = Int(y_cls[b])
            for c in range(C):
                y_sel_h.append(y_emb_h[cls_id * C + c])
        var y_sel_d = GpuTensor.from_host(ctx, y_sel_h, B, C)

        matmul_nt(ctx, self.t_sin, self.params.t_w, self.cond_raw, B, C, C)
        add_bias_fwd(ctx, self.cond_raw, self.params.t_b, B, C)
        add_inplace(ctx, self.cond_raw, y_sel_d)
        ctx.enqueue_function[_silu_fwd_kernel](
            self.cond_raw.device_buffer, self.cond_silu.device_buffer, Int32(B * C),
            grid_dim=ceildiv(B * C, DIT_BLOCK), block_dim=DIT_BLOCK,
        )

        # Patchify + pos_embed
        patchify_fwd(ctx, self.x_t_gpu, self.patches, B, self.config.img_size, self.config.patch_size, self.config.in_chans)
        matmul_nt(ctx, self.patches, self.params.patch_w, self.patch_proj, BN, C, pd)
        add_bias_fwd(ctx, self.patch_proj, self.params.patch_b, BN, C)
        ctx.enqueue_function[_add_pos_fwd_kernel](
            self.patch_proj.device_buffer, self.params.pos_embed.device_buffer, self.x_emb.device_buffer,
            Int32(B), Int32(N), Int32(C), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
        )

        # AdaLN-Zero DiT blocks
        for l in range(self.config.n_layer):
            if l == 0:
                ctx.enqueue_copy(self.acts[l].res2.device_buffer, self.x_emb.device_buffer)
            else:
                ctx.enqueue_copy(self.acts[l].res2.device_buffer, self.acts[l - 1].res2.device_buffer)

            matmul_nt(ctx, self.cond_silu, self.params.blocks[l].ada_w, self.acts[l].ada, B, 6 * C, C)
            add_bias_fwd(ctx, self.acts[l].ada, self.params.blocks[l].ada_b, B, 6 * C)

            layernorm_fwd(
                ctx, self.acts[l].res2, self.params.blocks[l].ln1_w, self.params.blocks[l].ln1_b,
                self.acts[l].ln1_raw, self.acts[l].ln1_mean, self.acts[l].ln1_rstd, BN, C, 1e-5, True,
            )
            ctx.enqueue_function[_adaln_mod_fwd_kernel](
                self.acts[l].ln1_raw.device_buffer, self.acts[l].ada.device_buffer, self.acts[l].ln1_mod.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(0), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            matmul_nt(ctx, self.acts[l].ln1_mod, self.params.blocks[l].c_attn_w, self.d_qkv, BN, 3 * C, C)
            add_bias_fwd(ctx, self.d_qkv, self.params.blocks[l].c_attn_b, BN, 3 * C)
            ctx.enqueue_function[_qkv_split_kernel](
                self.d_qkv.device_buffer, self.acts[l].q.device_buffer, self.acts[l].k.device_buffer, self.acts[l].v.device_buffer,
                Int32(B), Int32(N), Int32(H), Int32(hs), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            matmul_nt(ctx, self.acts[l].q, self.acts[l].k, self.d_att_scores, N, N, hs, B * H)
            softmax_fwd(ctx, self.d_att_scores, self.acts[l].att_probs, B, H, N, scale)
            matmul_nn(ctx, self.acts[l].att_probs, self.acts[l].v, self.d_att_heads, N, hs, N, B * H)
            ctx.enqueue_function[_heads_merge_kernel](
                self.d_att_heads.device_buffer, self.acts[l].att_out.device_buffer,
                Int32(B), Int32(N), Int32(H), Int32(hs), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            matmul_nt(ctx, self.acts[l].att_out, self.params.blocks[l].c_proj_w, self.acts[l].proj_out, BN, C, C)
            add_bias_fwd(ctx, self.acts[l].proj_out, self.params.blocks[l].c_proj_b, BN, C)
            ctx.enqueue_function[_adaln_gate_res_fwd_kernel](
                self.acts[l].res2.device_buffer, self.acts[l].proj_out.device_buffer, self.acts[l].ada.device_buffer,
                self.acts[l].res1.device_buffer, Int32(B), Int32(N), Int32(C), Int32(2),
                grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )

            layernorm_fwd(
                ctx, self.acts[l].res1, self.params.blocks[l].ln2_w, self.params.blocks[l].ln2_b,
                self.acts[l].ln2_raw, self.acts[l].ln2_mean, self.acts[l].ln2_rstd, BN, C, 1e-5, True,
            )
            ctx.enqueue_function[_adaln_mod_fwd_kernel](
                self.acts[l].ln2_raw.device_buffer, self.acts[l].ada.device_buffer, self.acts[l].ln2_mod.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(3), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            matmul_nt(ctx, self.acts[l].ln2_mod, self.params.blocks[l].mlp_fc_w, self.acts[l].mlp_fc, BN, 4 * C, C)
            add_bias_fwd(ctx, self.acts[l].mlp_fc, self.params.blocks[l].mlp_fc_b, BN, 4 * C)
            gelu_fwd(ctx, self.acts[l].mlp_fc, self.acts[l].mlp_gelu)
            matmul_nt(ctx, self.acts[l].mlp_gelu, self.params.blocks[l].mlp_proj_w, self.acts[l].mlp_proj, BN, C, 4 * C)
            add_bias_fwd(ctx, self.acts[l].mlp_proj, self.params.blocks[l].mlp_proj_b, BN, C)
            ctx.enqueue_function[_adaln_gate_res_fwd_kernel](
                self.acts[l].res1.device_buffer, self.acts[l].mlp_proj.device_buffer, self.acts[l].ada.device_buffer,
                self.acts[l].res2.device_buffer, Int32(B), Int32(N), Int32(C), Int32(5),
                grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )

        var last_idx = self.config.n_layer - 1
        layernorm_fwd(
            ctx, self.acts[last_idx].res2, self.params.ln_f_w, self.params.ln_f_b,
            self.ln_f_out, self.ln_f_mean, self.ln_f_rstd, BN, C, 1e-5, True,
        )
        matmul_nt(ctx, self.ln_f_out, self.params.out_w, self.out_patches, BN, pd, C)
        add_bias_fwd(ctx, self.out_patches, self.params.out_b, BN, pd)
        patchify_bwd(ctx, self.out_patches, self.pred_eps, B, self.config.img_size, self.config.patch_size, self.config.in_chans)

        var total_px = self.pred_eps.numel()
        var losses_dev = ctx.enqueue_create_buffer[DType.float32](total_px)
        var losses_host = ctx.enqueue_create_host_buffer[DType.float32](total_px)
        ctx.enqueue_function[_mse_fwd_bwd_kernel](
            self.pred_eps.device_buffer, self.eps_tgt_gpu.device_buffer, self.d_pred.device_buffer,
            losses_dev, Int32(total_px), grid_dim=ceildiv(total_px, DIT_BLOCK), block_dim=DIT_BLOCK,
        )
        ctx.enqueue_copy(losses_host, losses_dev)
        ctx.synchronize()
        var mse = Float32(0.0)
        for i in range(total_px):
            mse += losses_host[i]
        return mse / Float32(total_px)

    def backward(mut self, ctx: DeviceContext) raises:
        var B = self.batch_size; var N = self.config.num_patches(); var BN = B * N
        var C = self.config.n_embd; var H = self.config.n_head; var hs = C // H; var pd = self.config.patch_dim()
        var scale = Float32(1.0) / sqrt(Float32(hs))

        patchify_fwd(ctx, self.d_pred, self.d_out_patches, B, self.config.img_size, self.config.patch_size, self.config.in_chans)
        add_bias_bwd(ctx, self.d_out_patches, self.grads.out_b, BN, pd)
        matmul_nn(ctx, self.d_out_patches, self.params.out_w, self.d_ln, BN, C, pd)
        matmul_tn(ctx, self.d_out_patches, self.ln_f_out, self.grads.out_w, pd, C, BN, 1, True)

        var last_idx = self.config.n_layer - 1
        layernorm_bwd(
            ctx, self.d_ln, self.acts[last_idx].res2, self.params.ln_f_w,
            self.ln_f_mean, self.ln_f_rstd, self.d_res, self.grads.ln_f_w, self.grads.ln_f_b, BN, C, True,
        )

        self.d_cond_silu.zero_(ctx)

        for rev in range(self.config.n_layer):
            var l = self.config.n_layer - 1 - rev

            ctx.enqueue_function[_adaln_gate_bwd_param_kernel](
                self.d_res.device_buffer, self.acts[l].mlp_proj.device_buffer, self.d_ada.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(5), grid_dim=ceildiv(B * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            ctx.enqueue_function[_adaln_gate_bwd_sub_kernel](
                self.d_res.device_buffer, self.acts[l].ada.device_buffer, self.d_res_tmp.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(5), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            add_bias_bwd(ctx, self.d_res_tmp, self.grads.blocks[l].mlp_proj_b, BN, C)
            matmul_nn(ctx, self.d_res_tmp, self.params.blocks[l].mlp_proj_w, self.d_mlp_gelu, BN, 4 * C, C)
            matmul_tn(ctx, self.d_res_tmp, self.acts[l].mlp_gelu, self.grads.blocks[l].mlp_proj_w, C, 4 * C, BN, 1, True)
            gelu_bwd(ctx, self.acts[l].mlp_fc, self.d_mlp_gelu, self.d_mlp_fc)
            add_bias_bwd(ctx, self.d_mlp_fc, self.grads.blocks[l].mlp_fc_b, BN, 4 * C)
            matmul_nn(ctx, self.d_mlp_fc, self.params.blocks[l].mlp_fc_w, self.d_ln, BN, C, 4 * C)
            matmul_tn(ctx, self.d_mlp_fc, self.acts[l].ln2_mod, self.grads.blocks[l].mlp_fc_w, 4 * C, C, BN, 1, True)

            ctx.enqueue_function[_adaln_mod_bwd_params_kernel](
                self.d_ln.device_buffer, self.acts[l].ln2_raw.device_buffer, self.d_ada.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(3), grid_dim=ceildiv(B * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            ctx.enqueue_function[_adaln_mod_bwd_dx_kernel](
                self.d_ln.device_buffer, self.acts[l].ada.device_buffer, self.d_res_tmp.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(3), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            layernorm_bwd(
                ctx, self.d_res_tmp, self.acts[l].res1, self.params.blocks[l].ln2_w,
                self.acts[l].ln2_mean, self.acts[l].ln2_rstd, self.d_ln,
                self.grads.blocks[l].ln2_w, self.grads.blocks[l].ln2_b, BN, C, True,
            )
            add_inplace(ctx, self.d_res, self.d_ln)

            # Attention backward
            ctx.enqueue_function[_adaln_gate_bwd_param_kernel](
                self.d_res.device_buffer, self.acts[l].proj_out.device_buffer, self.d_ada.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(2), grid_dim=ceildiv(B * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            ctx.enqueue_function[_adaln_gate_bwd_sub_kernel](
                self.d_res.device_buffer, self.acts[l].ada.device_buffer, self.d_res_tmp.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(2), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            add_bias_bwd(ctx, self.d_res_tmp, self.grads.blocks[l].c_proj_b, BN, C)
            matmul_nn(ctx, self.d_res_tmp, self.params.blocks[l].c_proj_w, self.d_att_out, BN, C, C)
            matmul_tn(ctx, self.d_res_tmp, self.acts[l].att_out, self.grads.blocks[l].c_proj_w, C, C, BN, 1, True)

            ctx.enqueue_function[_heads_split_kernel](
                self.d_att_out.device_buffer, self.d_att_heads.device_buffer,
                Int32(B), Int32(N), Int32(H), Int32(hs), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            matmul_nt(ctx, self.d_att_heads, self.acts[l].v, self.d_att_probs, N, N, hs, B * H)
            matmul_tn(ctx, self.acts[l].att_probs, self.d_att_heads, self.d_v, N, hs, N, B * H, False)
            softmax_bwd(ctx, self.d_att_probs, self.acts[l].att_probs, self.d_att_scores, B, H, N, scale)
            matmul_nn(ctx, self.d_att_scores, self.acts[l].k, self.d_q, N, hs, N, B * H)
            matmul_tn(ctx, self.d_att_scores, self.acts[l].q, self.d_k, N, hs, N, B * H, False)
            ctx.enqueue_function[_qkv_merge_grad_kernel](
                self.d_q.device_buffer, self.d_k.device_buffer, self.d_v.device_buffer, self.d_qkv.device_buffer,
                Int32(B), Int32(N), Int32(H), Int32(hs), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            add_bias_bwd(ctx, self.d_qkv, self.grads.blocks[l].c_attn_b, BN, 3 * C)
            matmul_nn(ctx, self.d_qkv, self.params.blocks[l].c_attn_w, self.d_ln, BN, C, 3 * C)
            matmul_tn(ctx, self.d_qkv, self.acts[l].ln1_mod, self.grads.blocks[l].c_attn_w, 3 * C, C, BN, 1, True)

            ctx.enqueue_function[_adaln_mod_bwd_params_kernel](
                self.d_ln.device_buffer, self.acts[l].ln1_raw.device_buffer, self.d_ada.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(0), grid_dim=ceildiv(B * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            ctx.enqueue_function[_adaln_mod_bwd_dx_kernel](
                self.d_ln.device_buffer, self.acts[l].ada.device_buffer, self.d_res_tmp.device_buffer,
                Int32(B), Int32(N), Int32(C), Int32(0), grid_dim=ceildiv(BN * C, DIT_BLOCK), block_dim=DIT_BLOCK,
            )
            if l == 0:
                layernorm_bwd(
                    ctx, self.d_res_tmp, self.x_emb, self.params.blocks[l].ln1_w,
                    self.acts[l].ln1_mean, self.acts[l].ln1_rstd, self.d_ln,
                    self.grads.blocks[l].ln1_w, self.grads.blocks[l].ln1_b, BN, C, True,
                )
            else:
                layernorm_bwd(
                    ctx, self.d_res_tmp, self.acts[l - 1].res2, self.params.blocks[l].ln1_w,
                    self.acts[l].ln1_mean, self.acts[l].ln1_rstd, self.d_ln,
                    self.grads.blocks[l].ln1_w, self.grads.blocks[l].ln1_b, BN, C, True,
                )
            add_inplace(ctx, self.d_res, self.d_ln)

            # AdaLN projection backward
            add_bias_bwd(ctx, self.d_ada, self.grads.blocks[l].ada_b, B, 6 * C)
            matmul_nn(ctx, self.d_ada, self.params.blocks[l].ada_w, self.d_cond_raw, B, C, 6 * C)
            add_inplace(ctx, self.d_cond_silu, self.d_cond_raw)
            matmul_tn(ctx, self.d_ada, self.cond_silu, self.grads.blocks[l].ada_w, 6 * C, C, B, 1, True)

        # Conditioning backward
        ctx.enqueue_function[_silu_bwd_kernel](
            self.cond_raw.device_buffer, self.d_cond_silu.device_buffer, self.d_cond_raw.device_buffer,
            Int32(B * C), grid_dim=ceildiv(B * C, DIT_BLOCK), block_dim=DIT_BLOCK,
        )
        add_bias_bwd(ctx, self.d_cond_raw, self.grads.t_b, B, C)
        matmul_tn(ctx, self.d_cond_raw, self.t_sin, self.grads.t_w, C, C, B, 1, True)
        var d_cond_h = self.d_cond_raw.to_host(ctx)
        var dy_h = self.grads.y_emb.to_host(ctx)
        for b in range(B):
            var cls_id = Int(self.y_cls_last[b])
            for c in range(C):
                dy_h[cls_id * C + c] += d_cond_h[b * C + c]
        var dy_tmp = GpuTensor.from_host(ctx, dy_h, self.config.num_classes, C)
        ctx.enqueue_copy(self.grads.y_emb.device_buffer, dy_tmp.device_buffer)

        # Patch & pos_embed backward
        ctx.enqueue_function[_add_pos_bwd_kernel](
            self.d_res.device_buffer, self.grads.pos_embed.device_buffer, Int32(B), Int32(N), Int32(C),
            grid_dim=ceildiv(N * C, DIT_BLOCK), block_dim=DIT_BLOCK,
        )
        add_bias_bwd(ctx, self.d_res, self.grads.patch_b, BN, C)
        matmul_tn(ctx, self.d_res, self.patches, self.grads.patch_w, C, pd, BN, 1, True)
        ctx.synchronize()


def step_dit_adamw(
    ctx: DeviceContext, mut dit: DiT, lr: Float32, tc: TrainConfig, step: Int
) raises:
    var b1 = tc.beta1; var b2 = tc.beta2; var wd = tc.weight_decay; var eps = Float32(1e-8)
    adamw_step(ctx, dit.params.patch_w, dit.grads.patch_w, dit.opt_m.patch_w, dit.opt_v.patch_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, dit.params.patch_b, dit.grads.patch_b, dit.opt_m.patch_b, dit.opt_v.patch_b, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, dit.params.pos_embed, dit.grads.pos_embed, dit.opt_m.pos_embed, dit.opt_v.pos_embed, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, dit.params.t_w, dit.grads.t_w, dit.opt_m.t_w, dit.opt_v.t_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, dit.params.t_b, dit.grads.t_b, dit.opt_m.t_b, dit.opt_v.t_b, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, dit.params.y_emb, dit.grads.y_emb, dit.opt_m.y_emb, dit.opt_v.y_emb, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, dit.params.ln_f_w, dit.grads.ln_f_w, dit.opt_m.ln_f_w, dit.opt_v.ln_f_w, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, dit.params.ln_f_b, dit.grads.ln_f_b, dit.opt_m.ln_f_b, dit.opt_v.ln_f_b, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, dit.params.out_w, dit.grads.out_w, dit.opt_m.out_w, dit.opt_v.out_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, dit.params.out_b, dit.grads.out_b, dit.opt_m.out_b, dit.opt_v.out_b, lr, b1, b2, eps, 0.0, step)
    for l in range(dit.config.n_layer):
        adamw_step(ctx, dit.params.blocks[l].ln1_w, dit.grads.blocks[l].ln1_w, dit.opt_m.blocks[l].ln1_w, dit.opt_v.blocks[l].ln1_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, dit.params.blocks[l].ln1_b, dit.grads.blocks[l].ln1_b, dit.opt_m.blocks[l].ln1_b, dit.opt_v.blocks[l].ln1_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, dit.params.blocks[l].c_attn_w, dit.grads.blocks[l].c_attn_w, dit.opt_m.blocks[l].c_attn_w, dit.opt_v.blocks[l].c_attn_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, dit.params.blocks[l].c_attn_b, dit.grads.blocks[l].c_attn_b, dit.opt_m.blocks[l].c_attn_b, dit.opt_v.blocks[l].c_attn_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, dit.params.blocks[l].c_proj_w, dit.grads.blocks[l].c_proj_w, dit.opt_m.blocks[l].c_proj_w, dit.opt_v.blocks[l].c_proj_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, dit.params.blocks[l].c_proj_b, dit.grads.blocks[l].c_proj_b, dit.opt_m.blocks[l].c_proj_b, dit.opt_v.blocks[l].c_proj_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, dit.params.blocks[l].ln2_w, dit.grads.blocks[l].ln2_w, dit.opt_m.blocks[l].ln2_w, dit.opt_v.blocks[l].ln2_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, dit.params.blocks[l].ln2_b, dit.grads.blocks[l].ln2_b, dit.opt_m.blocks[l].ln2_b, dit.opt_v.blocks[l].ln2_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, dit.params.blocks[l].mlp_fc_w, dit.grads.blocks[l].mlp_fc_w, dit.opt_m.blocks[l].mlp_fc_w, dit.opt_v.blocks[l].mlp_fc_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, dit.params.blocks[l].mlp_fc_b, dit.grads.blocks[l].mlp_fc_b, dit.opt_m.blocks[l].mlp_fc_b, dit.opt_v.blocks[l].mlp_fc_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, dit.params.blocks[l].mlp_proj_w, dit.grads.blocks[l].mlp_proj_w, dit.opt_m.blocks[l].mlp_proj_w, dit.opt_v.blocks[l].mlp_proj_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, dit.params.blocks[l].mlp_proj_b, dit.grads.blocks[l].mlp_proj_b, dit.opt_m.blocks[l].mlp_proj_b, dit.opt_v.blocks[l].mlp_proj_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, dit.params.blocks[l].ada_w, dit.grads.blocks[l].ada_w, dit.opt_m.blocks[l].ada_w, dit.opt_v.blocks[l].ada_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, dit.params.blocks[l].ada_b, dit.grads.blocks[l].ada_b, dit.opt_m.blocks[l].ada_b, dit.opt_v.blocks[l].ada_b, lr, b1, b2, eps, 0.0, step)
    ctx.synchronize()
