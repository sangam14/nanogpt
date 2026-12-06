"""Multi-Token Prediction (MTP) wrapper over GPT (Gloeckle et al. 2024, arXiv:2404.19737)."""

from std.math import ceildiv, sqrt
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import (
    GPT,
    BlockTensors,
    BlockActivations,
    _init_normal_tensor,
    _init_ones_tensor,
    _qkv_split_kernel,
    _qkv_merge_grad_kernel,
    _heads_merge_kernel,
    _heads_split_kernel,
    _upload_int32,
    MODEL_BLOCK,
)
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
from nanogpt.kernels.attention import causal_softmax_fwd, causal_softmax_bwd
from nanogpt.kernels.rope import rope_fwd, rope_bwd
from nanogpt.kernels.loss import cross_entropy_fwd_bwd_inplace
from nanogpt.kernels.optimizer import grad_norm_sq_into, scale_tensor, adamw_step


struct MTPAdamWState(Movable):
    """AdamW moments for `GPT` trunk + `mtp_heads`."""

    var trunk_m: List[BlockTensors]
    var trunk_v: List[BlockTensors]
    var wte_m: GpuTensor
    var wte_v: GpuTensor
    var wpe_m: GpuTensor
    var wpe_v: GpuTensor
    var ln_f_w_m: GpuTensor
    var ln_f_w_v: GpuTensor
    var ln_f_b_m: GpuTensor
    var ln_f_b_v: GpuTensor
    var head_m: List[BlockTensors]
    var head_v: List[BlockTensors]

    def __init__(
        out self,
        var trunk_m: List[BlockTensors],
        var trunk_v: List[BlockTensors],
        var wte_m: GpuTensor,
        var wte_v: GpuTensor,
        var wpe_m: GpuTensor,
        var wpe_v: GpuTensor,
        var ln_f_w_m: GpuTensor,
        var ln_f_w_v: GpuTensor,
        var ln_f_b_m: GpuTensor,
        var ln_f_b_v: GpuTensor,
        var head_m: List[BlockTensors],
        var head_v: List[BlockTensors],
    ):
        self.trunk_m = trunk_m^
        self.trunk_v = trunk_v^
        self.wte_m = wte_m^
        self.wte_v = wte_v^
        self.wpe_m = wpe_m^
        self.wpe_v = wpe_v^
        self.ln_f_w_m = ln_f_w_m^
        self.ln_f_w_v = ln_f_w_v^
        self.ln_f_b_m = ln_f_b_m^
        self.ln_f_b_v = ln_f_b_v^
        self.head_m = head_m^
        self.head_v = head_v^

    @staticmethod
    def create(ctx: DeviceContext, cfg: GPTConfig) raises -> MTPAdamWState:
        var tm = List[BlockTensors]()
        var tv = List[BlockTensors]()
        for _ in range(cfg.n_layer):
            tm.append(BlockTensors.zeros(ctx, cfg))
            tv.append(BlockTensors.zeros(ctx, cfg))
        var hm = List[BlockTensors]()
        var hv = List[BlockTensors]()
        for _ in range(max(0, cfg.mtp_n - 1)):
            hm.append(BlockTensors.zeros(ctx, cfg))
            hv.append(BlockTensors.zeros(ctx, cfg))
        return MTPAdamWState(
            tm^,
            tv^,
            GpuTensor.zeros(ctx, cfg.vocab_size, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.vocab_size, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.block_size, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.block_size, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.n_embd),
            hm^,
            hv^,
        )


struct MTPModel(Movable):
    """Multi-Token Prediction model: shared `GPT` trunk + `mtp_n - 1` future Transformer heads."""

    var trunk: GPT
    var mtp_heads: List[BlockTensors]
    var mtp_grads: List[BlockTensors]
    var mtp_acts: List[BlockActivations]
    var mtp_ln_out: List[GpuTensor]
    var mtp_ln_mean: List[GpuTensor]
    var mtp_ln_rstd: List[GpuTensor]
    var mtp_logits: List[GpuTensor]
    var d_trunk_accum: GpuTensor

    def __init__(
        out self,
        var trunk: GPT,
        var mtp_heads: List[BlockTensors],
        var mtp_grads: List[BlockTensors],
        var mtp_acts: List[BlockActivations],
        var mtp_ln_out: List[GpuTensor],
        var mtp_ln_mean: List[GpuTensor],
        var mtp_ln_rstd: List[GpuTensor],
        var mtp_logits: List[GpuTensor],
        var d_trunk_accum: GpuTensor,
    ):
        self.trunk = trunk^
        self.mtp_heads = mtp_heads^
        self.mtp_grads = mtp_grads^
        self.mtp_acts = mtp_acts^
        self.mtp_ln_out = mtp_ln_out^
        self.mtp_ln_mean = mtp_ln_mean^
        self.mtp_ln_rstd = mtp_ln_rstd^
        self.mtp_logits = mtp_logits^
        self.d_trunk_accum = d_trunk_accum^

    @staticmethod
    def create(
        ctx: DeviceContext, cfg: GPTConfig, batch_size: Int, seq_len: Int
    ) raises -> MTPModel:
        if cfg.mtp_n < 1:
            raise Error("MTPModel.create: mtp_n must be >= 1")
        var trunk = GPT.create(ctx, cfg, batch_size, seq_len)
        var BT = batch_size * seq_len
        var C = cfg.n_embd
        var V = cfg.vocab_size
        var n_extra = cfg.mtp_n - 1

        var heads = List[BlockTensors]()
        var grads = List[BlockTensors]()
        var acts = List[BlockActivations]()
        var lns = List[GpuTensor]()
        var means = List[GpuTensor]()
        var rstds = List[GpuTensor]()
        var logits = List[GpuTensor]()
        for _ in range(n_extra):
            heads.append(BlockTensors.zeros(ctx, cfg))
            grads.append(BlockTensors.zeros(ctx, cfg))
            acts.append(BlockActivations.zeros(ctx, batch_size, seq_len, cfg))
            lns.append(GpuTensor.zeros(ctx, BT, C))
            means.append(GpuTensor.zeros(ctx, BT))
            rstds.append(GpuTensor.zeros(ctx, BT))
            logits.append(GpuTensor.zeros(ctx, BT, V))

        return MTPModel(
            trunk^,
            heads^,
            grads^,
            acts^,
            lns^,
            means^,
            rstds^,
            logits^,
            GpuTensor.zeros(ctx, BT, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: UInt64) raises:
        self.trunk.init_weights(ctx, seed)
        var s = seed + 999
        var base_std = Float32(0.02)
        var proj_std = base_std / sqrt(Float32(2 * self.trunk.config.n_layer))
        for h in range(len(self.mtp_heads)):
            _init_ones_tensor(ctx, self.mtp_heads[h].ln1_w)
            self.mtp_heads[h].ln1_b.zero_(ctx)
            _init_normal_tensor(ctx, self.mtp_heads[h].c_attn_w, base_std, s)
            self.mtp_heads[h].c_attn_b.zero_(ctx)
            _init_normal_tensor(ctx, self.mtp_heads[h].c_proj_w, proj_std, s)
            self.mtp_heads[h].c_proj_b.zero_(ctx)
            _init_ones_tensor(ctx, self.mtp_heads[h].ln2_w)
            self.mtp_heads[h].ln2_b.zero_(ctx)
            _init_normal_tensor(ctx, self.mtp_heads[h].mlp_fc_w, base_std, s)
            self.mtp_heads[h].mlp_fc_b.zero_(ctx)
            _init_normal_tensor(ctx, self.mtp_heads[h].mlp_proj_w, proj_std, s)
            self.mtp_heads[h].mlp_proj_b.zero_(ctx)

    def zero_grad(mut self, ctx: DeviceContext) raises:
        self.trunk.zero_grad(ctx)
        for h in range(len(self.mtp_grads)):
            self.mtp_grads[h].ln1_w.zero_(ctx)
            self.mtp_grads[h].ln1_b.zero_(ctx)
            self.mtp_grads[h].c_attn_w.zero_(ctx)
            self.mtp_grads[h].c_attn_b.zero_(ctx)
            self.mtp_grads[h].c_proj_w.zero_(ctx)
            self.mtp_grads[h].c_proj_b.zero_(ctx)
            self.mtp_grads[h].ln2_w.zero_(ctx)
            self.mtp_grads[h].ln2_b.zero_(ctx)
            self.mtp_grads[h].mlp_fc_w.zero_(ctx)
            self.mtp_grads[h].mlp_fc_b.zero_(ctx)
            self.mtp_grads[h].mlp_proj_w.zero_(ctx)
            self.mtp_grads[h].mlp_proj_b.zero_(ctx)

    def forward_mtp(
        mut self,
        ctx: DeviceContext,
        idx: List[Int32],
        targets_flat: List[Int32],
        train_mode: Bool,
        seed: UInt64,
    ) raises -> Float32:
        """Compute averaged MTP loss across `k = 1..mtp_n` future token offsets."""
        var B = self.trunk.batch_size
        var T = len(idx) // B
        var BT = B * T
        var C = self.trunk.config.n_embd
        var H = self.trunk.config.n_head
        var hs = C // H
        var V = self.trunk.config.vocab_size
        var scale = Float32(1.0) / sqrt(Float32(hs))
        var has_bias = self.trunk.config.bias
        var drop_p = self.trunk.config.dropout
        var mtp_n = self.trunk.config.mtp_n

        if len(targets_flat) != BT * mtp_n:
            raise Error("MTPModel.forward_mtp: targets_flat must have length B * T * mtp_n")

        var tgt0 = List[Int32](capacity=BT)
        for i in range(BT):
            tgt0.append(targets_flat[i])

        var total_loss = self.trunk.forward(ctx, idx, tgt0, train_mode, seed)
        var last_idx = self.trunk.config.n_layer - 1

        for h in range(mtp_n - 1):
            # Forward future head `h` on top of trunk output `blocks_act[last_idx].res2`
            layernorm_fwd(
                ctx,
                self.trunk.blocks_act[last_idx].res2,
                self.mtp_heads[h].ln1_w,
                self.mtp_heads[h].ln1_b,
                self.mtp_acts[h].ln1_out,
                self.mtp_acts[h].ln1_mean,
                self.mtp_acts[h].ln1_rstd,
                BT,
                C,
                1e-5,
                has_bias,
            )
            matmul_nt(ctx, self.mtp_acts[h].ln1_out, self.mtp_heads[h].c_attn_w, self.trunk.d_qkv, BT, 3 * C, C)
            if has_bias:
                add_bias_fwd(ctx, self.trunk.d_qkv, self.mtp_heads[h].c_attn_b, BT, 3 * C)
            ctx.enqueue_function[_qkv_split_kernel](
                self.trunk.d_qkv.device_buffer,
                self.mtp_acts[h].q.device_buffer,
                self.mtp_acts[h].k.device_buffer,
                self.mtp_acts[h].v.device_buffer,
                Int32(B),
                Int32(T),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BT * C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
            if self.trunk.config.use_rope:
                rope_fwd(ctx, self.mtp_acts[h].q, B, H, T, hs, 0, self.trunk.config.rope_theta)
                rope_fwd(ctx, self.mtp_acts[h].k, B, H, T, hs, 0, self.trunk.config.rope_theta)
            matmul_nt(ctx, self.mtp_acts[h].q, self.mtp_acts[h].k, self.trunk.d_att_scores, T, T, hs, B * H)
            causal_softmax_fwd(ctx, self.trunk.d_att_scores, self.mtp_acts[h].att_probs, B, H, T, scale)
            dropout_fwd(
                ctx,
                self.mtp_acts[h].att_probs,
                self.mtp_acts[h].att_probs_drop,
                self.mtp_acts[h].att_drop_mask,
                drop_p,
                seed + UInt64(500 + h * 10),
                train_mode,
            )
            matmul_nn(ctx, self.mtp_acts[h].att_probs_drop, self.mtp_acts[h].v, self.trunk.d_att_out_heads, T, hs, T, B * H)
            ctx.enqueue_function[_heads_merge_kernel](
                self.trunk.d_att_out_heads.device_buffer,
                self.mtp_acts[h].att_out.device_buffer,
                Int32(B),
                Int32(T),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BT * C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
            matmul_nt(ctx, self.mtp_acts[h].att_out, self.mtp_heads[h].c_proj_w, self.trunk.d_res, BT, C, C)
            if has_bias:
                add_bias_fwd(ctx, self.trunk.d_res, self.mtp_heads[h].c_proj_b, BT, C)
            dropout_fwd(
                ctx,
                self.trunk.d_res,
                self.trunk.d_res_tmp,
                self.mtp_acts[h].proj_drop_mask,
                drop_p,
                seed + UInt64(501 + h * 10),
                train_mode,
            )
            add_into(ctx, self.trunk.blocks_act[last_idx].res2, self.trunk.d_res_tmp, self.mtp_acts[h].res1)

            layernorm_fwd(
                ctx,
                self.mtp_acts[h].res1,
                self.mtp_heads[h].ln2_w,
                self.mtp_heads[h].ln2_b,
                self.mtp_acts[h].ln2_out,
                self.mtp_acts[h].ln2_mean,
                self.mtp_acts[h].ln2_rstd,
                BT,
                C,
                1e-5,
                has_bias,
            )
            matmul_nt(ctx, self.mtp_acts[h].ln2_out, self.mtp_heads[h].mlp_fc_w, self.mtp_acts[h].mlp_fc, BT, 4 * C, C)
            if has_bias:
                add_bias_fwd(ctx, self.mtp_acts[h].mlp_fc, self.mtp_heads[h].mlp_fc_b, BT, 4 * C)
            gelu_fwd(ctx, self.mtp_acts[h].mlp_fc, self.mtp_acts[h].mlp_gelu)
            matmul_nt(ctx, self.mtp_acts[h].mlp_gelu, self.mtp_heads[h].mlp_proj_w, self.trunk.d_res, BT, C, 4 * C)
            if has_bias:
                add_bias_fwd(ctx, self.trunk.d_res, self.mtp_heads[h].mlp_proj_b, BT, C)
            dropout_fwd(
                ctx,
                self.trunk.d_res,
                self.trunk.d_res_tmp,
                self.mtp_acts[h].mlp_drop_mask,
                drop_p,
                seed + UInt64(502 + h * 10),
                train_mode,
            )
            add_into(ctx, self.mtp_acts[h].res1, self.trunk.d_res_tmp, self.mtp_acts[h].res2)

            layernorm_fwd(
                ctx,
                self.mtp_acts[h].res2,
                self.trunk.params.ln_f_w,
                self.trunk.params.ln_f_b,
                self.mtp_ln_out[h],
                self.mtp_ln_mean[h],
                self.mtp_ln_rstd[h],
                BT,
                C,
                1e-5,
                has_bias,
            )
            matmul_nt(ctx, self.mtp_ln_out[h], self.trunk.params.wte, self.mtp_logits[h], BT, V, C)

            var tgt_k = List[Int32](capacity=BT)
            var offset_k = (h + 1) * BT
            for i in range(BT):
                tgt_k.append(targets_flat[offset_k + i])
            _upload_int32(ctx, tgt_k, self.trunk.targets_gpu)
            total_loss += cross_entropy_fwd_bwd_inplace(
                ctx, self.mtp_logits[h], self.trunk.targets_gpu, B, T, V
            )

        return total_loss / Float32(mtp_n)

    def backward_mtp(mut self, ctx: DeviceContext) raises:
        """Backprop averaged MTP loss through future heads and shared trunk."""
        var B = self.trunk.batch_size
        var T = self.trunk.cur_seq_len
        var BT = B * T
        var C = self.trunk.config.n_embd
        var H = self.trunk.config.n_head
        var hs = C // H
        var V = self.trunk.config.vocab_size
        var scale = Float32(1.0) / sqrt(Float32(hs))
        var has_bias = self.trunk.config.bias
        var drop_p = self.trunk.config.dropout
        var mtp_n = self.trunk.config.mtp_n
        var inv_mtp = Float32(1.0) / Float32(mtp_n)
        var last_idx = self.trunk.config.n_layer - 1

        self.d_trunk_accum.zero_(ctx)

        for h in range(mtp_n - 1):
            scale_tensor(ctx, self.mtp_logits[h], inv_mtp)
            matmul_nn(ctx, self.mtp_logits[h], self.trunk.params.wte, self.trunk.d_ln, BT, C, V)
            matmul_tn(ctx, self.mtp_logits[h], self.mtp_ln_out[h], self.trunk.grads.wte, V, C, BT, 1, True)

            layernorm_bwd(
                ctx,
                self.trunk.d_ln,
                self.mtp_acts[h].res2,
                self.trunk.params.ln_f_w,
                self.mtp_ln_mean[h],
                self.mtp_ln_rstd[h],
                self.trunk.d_res,
                self.trunk.grads.ln_f_w,
                self.trunk.grads.ln_f_b,
                BT,
                C,
                has_bias,
            )

            dropout_bwd(ctx, self.trunk.d_res, self.mtp_acts[h].mlp_drop_mask, self.trunk.d_res_tmp, drop_p)
            if has_bias:
                add_bias_bwd(ctx, self.trunk.d_res_tmp, self.mtp_grads[h].mlp_proj_b, BT, C)
            matmul_nn(ctx, self.trunk.d_res_tmp, self.mtp_heads[h].mlp_proj_w, self.trunk.d_mlp_gelu, BT, 4 * C, C)
            matmul_tn(ctx, self.trunk.d_res_tmp, self.mtp_acts[h].mlp_gelu, self.mtp_grads[h].mlp_proj_w, C, 4 * C, BT, 1, True)

            gelu_bwd(ctx, self.mtp_acts[h].mlp_fc, self.trunk.d_mlp_gelu, self.trunk.d_mlp_fc)
            if has_bias:
                add_bias_bwd(ctx, self.trunk.d_mlp_fc, self.mtp_grads[h].mlp_fc_b, BT, 4 * C)
            matmul_nn(ctx, self.trunk.d_mlp_fc, self.mtp_heads[h].mlp_fc_w, self.trunk.d_ln, BT, C, 4 * C)
            matmul_tn(ctx, self.trunk.d_mlp_fc, self.mtp_acts[h].ln2_out, self.mtp_grads[h].mlp_fc_w, 4 * C, C, BT, 1, True)

            layernorm_bwd(
                ctx,
                self.trunk.d_ln,
                self.mtp_acts[h].res1,
                self.mtp_heads[h].ln2_w,
                self.mtp_acts[h].ln2_mean,
                self.mtp_acts[h].ln2_rstd,
                self.trunk.d_res_tmp,
                self.mtp_grads[h].ln2_w,
                self.mtp_grads[h].ln2_b,
                BT,
                C,
                has_bias,
            )
            add_inplace(ctx, self.trunk.d_res, self.trunk.d_res_tmp)

            dropout_bwd(ctx, self.trunk.d_res, self.mtp_acts[h].proj_drop_mask, self.trunk.d_res_tmp, drop_p)
            if has_bias:
                add_bias_bwd(ctx, self.trunk.d_res_tmp, self.mtp_grads[h].c_proj_b, BT, C)
            matmul_nn(ctx, self.trunk.d_res_tmp, self.mtp_heads[h].c_proj_w, self.trunk.d_att_out, BT, C, C)
            matmul_tn(ctx, self.trunk.d_res_tmp, self.mtp_acts[h].att_out, self.mtp_grads[h].c_proj_w, C, C, BT, 1, True)

            ctx.enqueue_function[_heads_split_kernel](
                self.trunk.d_att_out.device_buffer,
                self.trunk.d_att_out_heads.device_buffer,
                Int32(B),
                Int32(T),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BT * C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
            matmul_nt(ctx, self.trunk.d_att_out_heads, self.mtp_acts[h].v, self.trunk.d_att_probs_drop, T, T, hs, B * H)
            matmul_tn(ctx, self.mtp_acts[h].att_probs_drop, self.trunk.d_att_out_heads, self.trunk.d_v, T, hs, T, B * H, False)
            dropout_bwd(ctx, self.trunk.d_att_probs_drop, self.mtp_acts[h].att_drop_mask, self.trunk.d_att_probs, drop_p)
            causal_softmax_bwd(ctx, self.trunk.d_att_probs, self.mtp_acts[h].att_probs, self.trunk.d_att_scores, B, H, T, scale)
            matmul_nn(ctx, self.trunk.d_att_scores, self.mtp_acts[h].k, self.trunk.d_q, T, hs, T, B * H)
            matmul_tn(ctx, self.trunk.d_att_scores, self.mtp_acts[h].q, self.trunk.d_k, T, hs, T, B * H, False)
            if self.trunk.config.use_rope:
                rope_bwd(ctx, self.trunk.d_q, B, H, T, hs, 0, self.trunk.config.rope_theta)
                rope_bwd(ctx, self.trunk.d_k, B, H, T, hs, 0, self.trunk.config.rope_theta)
            ctx.enqueue_function[_qkv_merge_grad_kernel](
                self.trunk.d_q.device_buffer,
                self.trunk.d_k.device_buffer,
                self.trunk.d_v.device_buffer,
                self.trunk.d_qkv.device_buffer,
                Int32(B),
                Int32(T),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BT * C, MODEL_BLOCK),
                block_dim=MODEL_BLOCK,
            )
            if has_bias:
                add_bias_bwd(ctx, self.trunk.d_qkv, self.mtp_grads[h].c_attn_b, BT, 3 * C)
            matmul_nn(ctx, self.trunk.d_qkv, self.mtp_heads[h].c_attn_w, self.trunk.d_ln, BT, C, 3 * C)
            matmul_tn(ctx, self.trunk.d_qkv, self.mtp_acts[h].ln1_out, self.mtp_grads[h].c_attn_w, 3 * C, C, BT, 1, True)

            layernorm_bwd(
                ctx,
                self.trunk.d_ln,
                self.trunk.blocks_act[last_idx].res2,
                self.mtp_heads[h].ln1_w,
                self.mtp_acts[h].ln1_mean,
                self.mtp_acts[h].ln1_rstd,
                self.trunk.d_res_tmp,
                self.mtp_grads[h].ln1_w,
                self.mtp_grads[h].ln1_b,
                BT,
                C,
                has_bias,
            )
            add_inplace(ctx, self.trunk.d_res, self.trunk.d_res_tmp)
            add_inplace(ctx, self.d_trunk_accum, self.trunk.d_res)

        # Backprop NTP head (k=0) and add accumulated MTP head gradients into trunk
        scale_tensor(ctx, self.trunk.logits, inv_mtp)
        self.trunk.backward_head(ctx)
        add_inplace(ctx, self.trunk.d_res, self.d_trunk_accum)
        self.trunk.backward_trunk(ctx)


def step_mtp_adamw(
    ctx: DeviceContext,
    mut mtp: MTPModel,
    mut opt: MTPAdamWState,
    lr: Float32,
    tc: TrainConfig,
    step: Int,
) raises:
    """Apply AdamW to `MTPModel` trunk + MTP heads."""
    var b1 = tc.beta1
    var b2 = tc.beta2
    var wd = tc.weight_decay
    var eps = Float32(1e-8)

    adamw_step(ctx, mtp.trunk.params.wte, mtp.trunk.grads.wte, opt.wte_m, opt.wte_v, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, mtp.trunk.params.wpe, mtp.trunk.grads.wpe, opt.wpe_m, opt.wpe_v, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, mtp.trunk.params.ln_f_w, mtp.trunk.grads.ln_f_w, opt.ln_f_w_m, opt.ln_f_w_v, lr, b1, b2, eps, 0.0, step)
    if mtp.trunk.config.bias:
        adamw_step(ctx, mtp.trunk.params.ln_f_b, mtp.trunk.grads.ln_f_b, opt.ln_f_b_m, opt.ln_f_b_v, lr, b1, b2, eps, 0.0, step)

    for l in range(mtp.trunk.config.n_layer):
        adamw_step(ctx, mtp.trunk.params.blocks[l].ln1_w, mtp.trunk.grads.blocks[l].ln1_w, opt.trunk_m[l].ln1_w, opt.trunk_v[l].ln1_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, mtp.trunk.params.blocks[l].c_attn_w, mtp.trunk.grads.blocks[l].c_attn_w, opt.trunk_m[l].c_attn_w, opt.trunk_v[l].c_attn_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, mtp.trunk.params.blocks[l].c_proj_w, mtp.trunk.grads.blocks[l].c_proj_w, opt.trunk_m[l].c_proj_w, opt.trunk_v[l].c_proj_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, mtp.trunk.params.blocks[l].ln2_w, mtp.trunk.grads.blocks[l].ln2_w, opt.trunk_m[l].ln2_w, opt.trunk_v[l].ln2_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, mtp.trunk.params.blocks[l].mlp_fc_w, mtp.trunk.grads.blocks[l].mlp_fc_w, opt.trunk_m[l].mlp_fc_w, opt.trunk_v[l].mlp_fc_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, mtp.trunk.params.blocks[l].mlp_proj_w, mtp.trunk.grads.blocks[l].mlp_proj_w, opt.trunk_m[l].mlp_proj_w, opt.trunk_v[l].mlp_proj_w, lr, b1, b2, eps, wd, step)
        if mtp.trunk.config.bias:
            adamw_step(ctx, mtp.trunk.params.blocks[l].ln1_b, mtp.trunk.grads.blocks[l].ln1_b, opt.trunk_m[l].ln1_b, opt.trunk_v[l].ln1_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.trunk.params.blocks[l].c_attn_b, mtp.trunk.grads.blocks[l].c_attn_b, opt.trunk_m[l].c_attn_b, opt.trunk_v[l].c_attn_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.trunk.params.blocks[l].c_proj_b, mtp.trunk.grads.blocks[l].c_proj_b, opt.trunk_m[l].c_proj_b, opt.trunk_v[l].c_proj_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.trunk.params.blocks[l].ln2_b, mtp.trunk.grads.blocks[l].ln2_b, opt.trunk_m[l].ln2_b, opt.trunk_v[l].ln2_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.trunk.params.blocks[l].mlp_fc_b, mtp.trunk.grads.blocks[l].mlp_fc_b, opt.trunk_m[l].mlp_fc_b, opt.trunk_v[l].mlp_fc_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.trunk.params.blocks[l].mlp_proj_b, mtp.trunk.grads.blocks[l].mlp_proj_b, opt.trunk_m[l].mlp_proj_b, opt.trunk_v[l].mlp_proj_b, lr, b1, b2, eps, 0.0, step)

    for h in range(len(mtp.mtp_heads)):
        adamw_step(ctx, mtp.mtp_heads[h].ln1_w, mtp.mtp_grads[h].ln1_w, opt.head_m[h].ln1_w, opt.head_v[h].ln1_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, mtp.mtp_heads[h].c_attn_w, mtp.mtp_grads[h].c_attn_w, opt.head_m[h].c_attn_w, opt.head_v[h].c_attn_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, mtp.mtp_heads[h].c_proj_w, mtp.mtp_grads[h].c_proj_w, opt.head_m[h].c_proj_w, opt.head_v[h].c_proj_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, mtp.mtp_heads[h].ln2_w, mtp.mtp_grads[h].ln2_w, opt.head_m[h].ln2_w, opt.head_v[h].ln2_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, mtp.mtp_heads[h].mlp_fc_w, mtp.mtp_grads[h].mlp_fc_w, opt.head_m[h].mlp_fc_w, opt.head_v[h].mlp_fc_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, mtp.mtp_heads[h].mlp_proj_w, mtp.mtp_grads[h].mlp_proj_w, opt.head_m[h].mlp_proj_w, opt.head_v[h].mlp_proj_w, lr, b1, b2, eps, wd, step)
        if mtp.trunk.config.bias:
            adamw_step(ctx, mtp.mtp_heads[h].ln1_b, mtp.mtp_grads[h].ln1_b, opt.head_m[h].ln1_b, opt.head_v[h].ln1_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.mtp_heads[h].c_attn_b, mtp.mtp_grads[h].c_attn_b, opt.head_m[h].c_attn_b, opt.head_v[h].c_attn_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.mtp_heads[h].c_proj_b, mtp.mtp_grads[h].c_proj_b, opt.head_m[h].c_proj_b, opt.head_v[h].c_proj_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.mtp_heads[h].ln2_b, mtp.mtp_grads[h].ln2_b, opt.head_m[h].ln2_b, opt.head_v[h].ln2_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.mtp_heads[h].mlp_fc_b, mtp.mtp_grads[h].mlp_fc_b, opt.head_m[h].mlp_fc_b, opt.head_v[h].mlp_fc_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, mtp.mtp_heads[h].mlp_proj_b, mtp.mtp_grads[h].mlp_proj_b, opt.head_m[h].mlp_proj_b, opt.head_v[h].mlp_proj_b, lr, b1, b2, eps, 0.0, step)
    ctx.synchronize()
