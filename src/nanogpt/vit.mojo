"""Vision Transformer (ViT) model with explicit Metal GPU forward & backward passes.

Reuses `BlockTensors`, `BlockActivations`, and all core Transformer Metal kernels
from `nanogpt`, replacing token embeddings + causal softmax with:
  1. Image patchification + linear patch projection
  2. Learnable `[CLS]` token prepend + learnable 1D positional embedding
  3. Bidirectional (non-causal) multi-head self-attention
  4. `[CLS]` token pooling + linear classification head
"""

from std.math import ceildiv, exp, sqrt
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.config import GPTConfig, ViTConfig, TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import (
    BlockTensors,
    BlockActivations,
    _init_normal_tensor,
    _init_ones_tensor,
    _qkv_split_kernel,
    _qkv_merge_grad_kernel,
    _heads_merge_kernel,
    _heads_split_kernel,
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
from nanogpt.kernels.attention import softmax_fwd, softmax_bwd
from nanogpt.kernels.patch_embed import (
    patchify_fwd,
    cls_pos_add_fwd,
    cls_pos_add_bwd,
    cls_pool_fwd,
    cls_pool_bwd,
)
from nanogpt.kernels.loss import cross_entropy_fwd_bwd_inplace
from nanogpt.kernels.optimizer import grad_norm_sq_into, scale_tensor, adamw_step

comptime VIT_BLOCK = 256


struct ViTParameters(Movable):
    """All trainable weights (or gradients) of a Vision Transformer."""

    var patch_w: GpuTensor
    var patch_b: GpuTensor
    var cls_token: GpuTensor
    var pos_embed: GpuTensor
    var blocks: List[BlockTensors]
    var ln_f_w: GpuTensor
    var ln_f_b: GpuTensor
    var head_w: GpuTensor
    var head_b: GpuTensor

    def __init__(
        out self,
        var patch_w: GpuTensor,
        var patch_b: GpuTensor,
        var cls_token: GpuTensor,
        var pos_embed: GpuTensor,
        var blocks: List[BlockTensors],
        var ln_f_w: GpuTensor,
        var ln_f_b: GpuTensor,
        var head_w: GpuTensor,
        var head_b: GpuTensor,
    ):
        self.patch_w = patch_w^
        self.patch_b = patch_b^
        self.cls_token = cls_token^
        self.pos_embed = pos_embed^
        self.blocks = blocks^
        self.ln_f_w = ln_f_w^
        self.ln_f_b = ln_f_b^
        self.head_w = head_w^
        self.head_b = head_b^

    @staticmethod
    def zeros(ctx: DeviceContext, cfg: ViTConfig) raises -> ViTParameters:
        var C = cfg.n_embd
        var pd = cfg.patch_dim()
        var S = cfg.seq_len()
        var gpt_equiv = _to_gpt_cfg(cfg)
        var blocks = List[BlockTensors]()
        for _ in range(cfg.n_layer):
            blocks.append(BlockTensors.zeros(ctx, gpt_equiv))
        return ViTParameters(
            GpuTensor.zeros(ctx, C, pd),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, 1, C),
            GpuTensor.zeros(ctx, S, C),
            blocks^,
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, cfg.num_classes, C),
            GpuTensor.zeros(ctx, cfg.num_classes),
        )


def _to_gpt_cfg(cfg: ViTConfig) -> GPTConfig:
    return GPTConfig(
        block_size=cfg.seq_len(),
        vocab_size=cfg.num_classes,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
        bias=cfg.bias,
    )


struct ViTAdamWState(Movable):
    """First and second moment buffers (`m`, `v`) matching `ViTParameters`."""

    var m: ViTParameters
    var v: ViTParameters

    def __init__(out self, var m: ViTParameters, var v: ViTParameters):
        self.m = m^
        self.v = v^

    @staticmethod
    def create(ctx: DeviceContext, cfg: ViTConfig) raises -> ViTAdamWState:
        return ViTAdamWState(
            ViTParameters.zeros(ctx, cfg), ViTParameters.zeros(ctx, cfg)
        )


struct ViT(Movable):
    """Vision Transformer (ViT) with static Metal GPU activation & gradient buffers."""

    var config: ViTConfig
    var batch_size: Int
    var params: ViTParameters
    var grads: ViTParameters
    var imgs_gpu: GpuTensor
    var patches: GpuTensor
    var patch_proj: GpuTensor
    var labels_gpu: DeviceBuffer[DType.int32]
    var emb_raw: GpuTensor
    var emb_drop: GpuTensor
    var emb_drop_mask: GpuTensor
    var blocks_act: List[BlockActivations]
    var ln_f_out: GpuTensor
    var ln_f_mean: GpuTensor
    var ln_f_rstd: GpuTensor
    var cls_pooled: GpuTensor
    var logits: GpuTensor
    # Shared scratch buffers for forward & backward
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
    var d_pooled: GpuTensor
    var d_patch_proj: GpuTensor

    def __init__(
        out self,
        config: ViTConfig,
        batch_size: Int,
        var params: ViTParameters,
        var grads: ViTParameters,
        var imgs_gpu: GpuTensor,
        var patches: GpuTensor,
        var patch_proj: GpuTensor,
        var labels_gpu: DeviceBuffer[DType.int32],
        var emb_raw: GpuTensor,
        var emb_drop: GpuTensor,
        var emb_drop_mask: GpuTensor,
        var blocks_act: List[BlockActivations],
        var ln_f_out: GpuTensor,
        var ln_f_mean: GpuTensor,
        var ln_f_rstd: GpuTensor,
        var cls_pooled: GpuTensor,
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
        var d_pooled: GpuTensor,
        var d_patch_proj: GpuTensor,
    ):
        self.config = config.copy()
        self.batch_size = batch_size
        self.params = params^
        self.grads = grads^
        self.imgs_gpu = imgs_gpu^
        self.patches = patches^
        self.patch_proj = patch_proj^
        self.labels_gpu = labels_gpu^
        self.emb_raw = emb_raw^
        self.emb_drop = emb_drop^
        self.emb_drop_mask = emb_drop_mask^
        self.blocks_act = blocks_act^
        self.ln_f_out = ln_f_out^
        self.ln_f_mean = ln_f_mean^
        self.ln_f_rstd = ln_f_rstd^
        self.cls_pooled = cls_pooled^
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
        self.d_pooled = d_pooled^
        self.d_patch_proj = d_patch_proj^

    @staticmethod
    def create(ctx: DeviceContext, config: ViTConfig, batch_size: Int) raises -> ViT:
        if (
            batch_size <= 0
            or config.img_size <= 0
            or config.patch_size <= 0
            or config.img_size % config.patch_size != 0
            or config.in_chans <= 0
            or config.num_classes <= 0
            or config.n_layer <= 0
            or config.n_head <= 0
            or config.n_embd <= 0
            or config.n_embd % config.n_head != 0
        ):
            raise Error("ViT.create: invalid ViTConfig or batch_size")

        var B = batch_size
        var N = config.num_patches()
        var S = config.seq_len()
        var BS = B * S
        var C = config.n_embd
        var H = config.n_head
        var hs = C // H
        var pd = config.patch_dim()
        var gpt_equiv = _to_gpt_cfg(config)

        var blocks_act = List[BlockActivations]()
        for _ in range(config.n_layer):
            blocks_act.append(BlockActivations.zeros(ctx, B, S, gpt_equiv))

        return ViT(
            config,
            batch_size,
            ViTParameters.zeros(ctx, config),
            ViTParameters.zeros(ctx, config),
            GpuTensor.zeros(ctx, B, config.img_size, config.img_size, config.in_chans),
            GpuTensor.zeros(ctx, B * N, pd),
            GpuTensor.zeros(ctx, B * N, C),
            ctx.enqueue_create_buffer[DType.int32](B),
            GpuTensor.zeros(ctx, BS, C),
            GpuTensor.zeros(ctx, BS, C),
            GpuTensor.zeros(ctx, BS, C),
            blocks_act^,
            GpuTensor.zeros(ctx, BS, C),
            GpuTensor.zeros(ctx, BS),
            GpuTensor.zeros(ctx, BS),
            GpuTensor.zeros(ctx, B, C),
            GpuTensor.zeros(ctx, B, config.num_classes),
            GpuTensor.zeros(ctx, BS, C),
            GpuTensor.zeros(ctx, BS, C),
            GpuTensor.zeros(ctx, BS, C),
            GpuTensor.zeros(ctx, BS, 4 * C),
            GpuTensor.zeros(ctx, BS, 4 * C),
            GpuTensor.zeros(ctx, BS, 3 * C),
            GpuTensor.zeros(ctx, B * H, S, hs),
            GpuTensor.zeros(ctx, B * H, S, hs),
            GpuTensor.zeros(ctx, B * H, S, hs),
            GpuTensor.zeros(ctx, B * H, S, S),
            GpuTensor.zeros(ctx, B * H, S, S),
            GpuTensor.zeros(ctx, B * H, S, S),
            GpuTensor.zeros(ctx, B * H, S, hs),
            GpuTensor.zeros(ctx, BS, C),
            GpuTensor.zeros(ctx, B, C),
            GpuTensor.zeros(ctx, B * N, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: UInt64) raises:
        var s = seed
        var base_std = Float32(0.02)
        var proj_std = base_std / sqrt(Float32(2 * self.config.n_layer))
        _init_normal_tensor(ctx, self.params.patch_w, base_std, s)
        self.params.patch_b.zero_(ctx)
        _init_normal_tensor(ctx, self.params.cls_token, base_std, s)
        _init_normal_tensor(ctx, self.params.pos_embed, base_std, s)
        _init_ones_tensor(ctx, self.params.ln_f_w)
        self.params.ln_f_b.zero_(ctx)
        _init_normal_tensor(ctx, self.params.head_w, base_std, s)
        self.params.head_b.zero_(ctx)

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
        self.grads.patch_w.zero_(ctx)
        self.grads.patch_b.zero_(ctx)
        self.grads.cls_token.zero_(ctx)
        self.grads.pos_embed.zero_(ctx)
        self.grads.ln_f_w.zero_(ctx)
        self.grads.ln_f_b.zero_(ctx)
        self.grads.head_w.zero_(ctx)
        self.grads.head_b.zero_(ctx)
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
        var total = (
            self.params.patch_w.numel()
            + self.params.cls_token.numel()
            + self.params.pos_embed.numel()
            + self.params.ln_f_w.numel()
            + self.params.head_w.numel()
        )
        if self.config.bias:
            total += (
                self.params.patch_b.numel()
                + self.params.ln_f_b.numel()
                + self.params.head_b.numel()
            )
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

    def _run_forward_logits(
        mut self,
        ctx: DeviceContext,
        imgs: List[Float32],
        train_mode: Bool,
        seed: UInt64,
    ) raises:
        var B = self.batch_size
        var N = self.config.num_patches()
        var S = self.config.seq_len()
        var BS = B * S
        var C = self.config.n_embd
        var H = self.config.n_head
        var hs = C // H
        var pd = self.config.patch_dim()
        var scale = Float32(1.0) / sqrt(Float32(hs))
        var has_bias = self.config.bias
        var drop_p = self.config.dropout

        if len(imgs) != self.imgs_gpu.numel():
            raise Error("ViT.forward: imgs length mismatch")

        # Upload images
        var h_imgs = ctx.enqueue_create_host_buffer[DType.float32](len(imgs))
        for i in range(len(imgs)):
            h_imgs[i] = imgs[i]
        ctx.enqueue_copy(self.imgs_gpu.device_buffer, h_imgs)
        ctx.synchronize()

        # 1. Patchify + Patch Projection + [CLS] + Positional Embedding
        patchify_fwd(
            ctx, self.imgs_gpu, self.patches, B, self.config.img_size, self.config.patch_size, self.config.in_chans
        )
        matmul_nt(ctx, self.patches, self.params.patch_w, self.patch_proj, B * N, C, pd)
        if has_bias:
            add_bias_fwd(ctx, self.patch_proj, self.params.patch_b, B * N, C)
        cls_pos_add_fwd(
            ctx, self.patch_proj, self.params.cls_token, self.params.pos_embed, self.emb_raw, B, N, C
        )
        dropout_fwd(
            ctx, self.emb_raw, self.emb_drop, self.emb_drop_mask, drop_p, seed + 1, train_mode
        )

        # 2. Transformer Encoder Blocks (Bidirectional Attention)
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
                BS,
                C,
                1e-5,
                has_bias,
            )
            matmul_nt(
                ctx,
                self.blocks_act[l].ln1_out,
                self.params.blocks[l].c_attn_w,
                self.d_qkv,
                BS,
                3 * C,
                C,
            )
            if has_bias:
                add_bias_fwd(ctx, self.d_qkv, self.params.blocks[l].c_attn_b, BS, 3 * C)

            ctx.enqueue_function[_qkv_split_kernel](
                self.d_qkv.device_buffer,
                self.blocks_act[l].q.device_buffer,
                self.blocks_act[l].k.device_buffer,
                self.blocks_act[l].v.device_buffer,
                Int32(B),
                Int32(S),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BS * C, VIT_BLOCK),
                block_dim=VIT_BLOCK,
            )
            matmul_nt(
                ctx,
                self.blocks_act[l].q,
                self.blocks_act[l].k,
                self.d_att_scores,
                S,
                S,
                hs,
                B * H,
            )
            # Bidirectional softmax (no causal mask!)
            softmax_fwd(
                ctx,
                self.d_att_scores,
                self.blocks_act[l].att_probs,
                B,
                H,
                S,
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
            matmul_nn(
                ctx,
                self.blocks_act[l].att_probs_drop,
                self.blocks_act[l].v,
                self.d_att_out_heads,
                S,
                hs,
                S,
                B * H,
            )
            ctx.enqueue_function[_heads_merge_kernel](
                self.d_att_out_heads.device_buffer,
                self.blocks_act[l].att_out.device_buffer,
                Int32(B),
                Int32(S),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BS * C, VIT_BLOCK),
                block_dim=VIT_BLOCK,
            )
            matmul_nt(
                ctx,
                self.blocks_act[l].att_out,
                self.params.blocks[l].c_proj_w,
                self.d_res,
                BS,
                C,
                C,
            )
            if has_bias:
                add_bias_fwd(ctx, self.d_res, self.params.blocks[l].c_proj_b, BS, C)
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

            layernorm_fwd(
                ctx,
                self.blocks_act[l].res1,
                self.params.blocks[l].ln2_w,
                self.params.blocks[l].ln2_b,
                self.blocks_act[l].ln2_out,
                self.blocks_act[l].ln2_mean,
                self.blocks_act[l].ln2_rstd,
                BS,
                C,
                1e-5,
                has_bias,
            )
            matmul_nt(
                ctx,
                self.blocks_act[l].ln2_out,
                self.params.blocks[l].mlp_fc_w,
                self.blocks_act[l].mlp_fc,
                BS,
                4 * C,
                C,
            )
            if has_bias:
                add_bias_fwd(ctx, self.blocks_act[l].mlp_fc, self.params.blocks[l].mlp_fc_b, BS, 4 * C)
            gelu_fwd(ctx, self.blocks_act[l].mlp_fc, self.blocks_act[l].mlp_gelu)
            matmul_nt(
                ctx,
                self.blocks_act[l].mlp_gelu,
                self.params.blocks[l].mlp_proj_w,
                self.d_res,
                BS,
                C,
                4 * C,
            )
            if has_bias:
                add_bias_fwd(ctx, self.d_res, self.params.blocks[l].mlp_proj_b, BS, C)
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

        # 3. Final LayerNorm -> [CLS] Pool -> Classification Head
        var last_idx = self.config.n_layer - 1
        layernorm_fwd(
            ctx,
            self.blocks_act[last_idx].res2,
            self.params.ln_f_w,
            self.params.ln_f_b,
            self.ln_f_out,
            self.ln_f_mean,
            self.ln_f_rstd,
            BS,
            C,
            1e-5,
            has_bias,
        )
        cls_pool_fwd(ctx, self.ln_f_out, self.cls_pooled, B, S, C)
        matmul_nt(
            ctx,
            self.cls_pooled,
            self.params.head_w,
            self.logits,
            B,
            self.config.num_classes,
            C,
        )
        if has_bias:
            add_bias_fwd(ctx, self.logits, self.params.head_b, B, self.config.num_classes)

    def forward(
        mut self,
        ctx: DeviceContext,
        imgs: List[Float32],
        labels: List[Int32],
        train_mode: Bool,
        seed: UInt64,
    ) raises -> Float32:
        """Run ViT forward pass and return mean cross-entropy loss."""
        var B = self.batch_size
        var K = self.config.num_classes
        if len(labels) != B:
            raise Error("ViT.forward: labels length must equal batch_size")
        for i in range(B):
            if labels[i] < 0 or Int(labels[i]) >= K:
                raise Error("ViT.forward: label out of range [0, num_classes)")

        self._run_forward_logits(ctx, imgs, train_mode, seed)

        var h_lbl = ctx.enqueue_create_host_buffer[DType.int32](B)
        for i in range(B):
            h_lbl[i] = labels[i]
        ctx.enqueue_copy(self.labels_gpu, h_lbl)
        ctx.synchronize()
        return cross_entropy_fwd_bwd_inplace(ctx, self.logits, self.labels_gpu, B, 1, K)

    def forward_eval(
        mut self, ctx: DeviceContext, imgs: List[Float32], labels: List[Int32]
    ) raises -> Tuple[Float32, Int]:
        """Run ViT eval pass and return `(mean_loss, num_correct)`."""
        var B = self.batch_size
        var K = self.config.num_classes
        if len(labels) != B:
            raise Error("ViT.forward_eval: labels length must equal batch_size")
        self._run_forward_logits(ctx, imgs, False, 0)
        var logits_h = self.logits.to_host(ctx)
        var correct = 0
        for b in range(B):
            var best_k = 0
            var best_v = logits_h[b * K]
            for k in range(1, K):
                if logits_h[b * K + k] > best_v:
                    best_v = logits_h[b * K + k]
                    best_k = k
            if best_k == Int(labels[b]):
                correct += 1

        var h_lbl = ctx.enqueue_create_host_buffer[DType.int32](B)
        for i in range(B):
            h_lbl[i] = labels[i]
        ctx.enqueue_copy(self.labels_gpu, h_lbl)
        ctx.synchronize()
        var loss = cross_entropy_fwd_bwd_inplace(ctx, self.logits, self.labels_gpu, B, 1, K)
        return (loss, correct)

    def predict_probs(
        mut self, ctx: DeviceContext, imgs: List[Float32]
    ) raises -> Tuple[List[Int], List[Float32]]:
        """Run inference on `imgs` and return `(predicted_classes, top_confidences)`."""
        var B = self.batch_size
        var K = self.config.num_classes
        self._run_forward_logits(ctx, imgs, False, 0)
        var logits_h = self.logits.to_host(ctx)
        var preds = List[Int](capacity=B)
        var confs = List[Float32](capacity=B)
        for b in range(B):
            var base = b * K
            var max_v = logits_h[base]
            var best_k = 0
            for k in range(1, K):
                if logits_h[base + k] > max_v:
                    max_v = logits_h[base + k]
                    best_k = k
            var sum_exp = Float32(0.0)
            for k in range(K):
                sum_exp += exp(logits_h[base + k] - max_v)
            preds.append(best_k)
            confs.append(Float32(1.0) / sum_exp)  # exp(0) / sum_exp
        return (preds^, confs^)

    def backward(mut self, ctx: DeviceContext) raises:
        """Run explicit ViT backward pass, accumulating into `self.grads`."""
        var B = self.batch_size
        var N = self.config.num_patches()
        var S = self.config.seq_len()
        var BS = B * S
        var C = self.config.n_embd
        var H = self.config.n_head
        var hs = C // H
        var pd = self.config.patch_dim()
        var K = self.config.num_classes
        var scale = Float32(1.0) / sqrt(Float32(hs))
        var has_bias = self.config.bias
        var drop_p = self.config.dropout

        # 1. Classification head backward
        if has_bias:
            add_bias_bwd(ctx, self.logits, self.grads.head_b, B, K)
        matmul_nn(ctx, self.logits, self.params.head_w, self.d_pooled, B, C, K)
        matmul_tn(ctx, self.logits, self.cls_pooled, self.grads.head_w, K, C, B, 1, True)

        # 2. [CLS] pool backward -> d_ln [BS, C]
        cls_pool_bwd(ctx, self.d_pooled, self.d_ln, B, S, C)

        # 3. Final LayerNorm backward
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
            BS,
            C,
            has_bias,
        )

        # 4. Transformer blocks in reverse
        for rev in range(self.config.n_layer):
            var l = self.config.n_layer - 1 - rev

            dropout_bwd(
                ctx, self.d_res, self.blocks_act[l].mlp_drop_mask, self.d_res_tmp, drop_p
            )
            if has_bias:
                add_bias_bwd(ctx, self.d_res_tmp, self.grads.blocks[l].mlp_proj_b, BS, C)
            matmul_nn(
                ctx, self.d_res_tmp, self.params.blocks[l].mlp_proj_w, self.d_mlp_gelu, BS, 4 * C, C
            )
            matmul_tn(
                ctx, self.d_res_tmp, self.blocks_act[l].mlp_gelu, self.grads.blocks[l].mlp_proj_w, C, 4 * C, BS, 1, True
            )

            gelu_bwd(ctx, self.blocks_act[l].mlp_fc, self.d_mlp_gelu, self.d_mlp_fc)
            if has_bias:
                add_bias_bwd(ctx, self.d_mlp_fc, self.grads.blocks[l].mlp_fc_b, BS, 4 * C)
            matmul_nn(
                ctx, self.d_mlp_fc, self.params.blocks[l].mlp_fc_w, self.d_ln, BS, C, 4 * C
            )
            matmul_tn(
                ctx, self.d_mlp_fc, self.blocks_act[l].ln2_out, self.grads.blocks[l].mlp_fc_w, 4 * C, C, BS, 1, True
            )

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
                BS,
                C,
                has_bias,
            )
            add_inplace(ctx, self.d_res, self.d_res_tmp)

            dropout_bwd(
                ctx, self.d_res, self.blocks_act[l].proj_drop_mask, self.d_res_tmp, drop_p
            )
            if has_bias:
                add_bias_bwd(ctx, self.d_res_tmp, self.grads.blocks[l].c_proj_b, BS, C)
            matmul_nn(
                ctx, self.d_res_tmp, self.params.blocks[l].c_proj_w, self.d_att_out, BS, C, C
            )
            matmul_tn(
                ctx, self.d_res_tmp, self.blocks_act[l].att_out, self.grads.blocks[l].c_proj_w, C, C, BS, 1, True
            )

            ctx.enqueue_function[_heads_split_kernel](
                self.d_att_out.device_buffer,
                self.d_att_out_heads.device_buffer,
                Int32(B),
                Int32(S),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BS * C, VIT_BLOCK),
                block_dim=VIT_BLOCK,
            )

            matmul_nt(
                ctx, self.d_att_out_heads, self.blocks_act[l].v, self.d_att_probs_drop, S, S, hs, B * H
            )
            matmul_tn(
                ctx, self.blocks_act[l].att_probs_drop, self.d_att_out_heads, self.d_v, S, hs, S, B * H, False
            )

            dropout_bwd(
                ctx, self.d_att_probs_drop, self.blocks_act[l].att_drop_mask, self.d_att_probs, drop_p
            )
            # Bidirectional softmax backward
            softmax_bwd(
                ctx, self.d_att_probs, self.blocks_act[l].att_probs, self.d_att_scores, B, H, S, scale
            )

            matmul_nn(
                ctx, self.d_att_scores, self.blocks_act[l].k, self.d_q, S, hs, S, B * H
            )
            matmul_tn(
                ctx, self.d_att_scores, self.blocks_act[l].q, self.d_k, S, hs, S, B * H, False
            )

            ctx.enqueue_function[_qkv_merge_grad_kernel](
                self.d_q.device_buffer,
                self.d_k.device_buffer,
                self.d_v.device_buffer,
                self.d_qkv.device_buffer,
                Int32(B),
                Int32(S),
                Int32(H),
                Int32(hs),
                grid_dim=ceildiv(BS * C, VIT_BLOCK),
                block_dim=VIT_BLOCK,
            )

            if has_bias:
                add_bias_bwd(ctx, self.d_qkv, self.grads.blocks[l].c_attn_b, BS, 3 * C)
            matmul_nn(
                ctx, self.d_qkv, self.params.blocks[l].c_attn_w, self.d_ln, BS, C, 3 * C
            )
            matmul_tn(
                ctx, self.d_qkv, self.blocks_act[l].ln1_out, self.grads.blocks[l].c_attn_w, 3 * C, C, BS, 1, True
            )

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
                    BS,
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
                    BS,
                    C,
                    has_bias,
                )
            add_inplace(ctx, self.d_res, self.d_res_tmp)

        # 5. Patch + [CLS] + Positional embedding backward
        dropout_bwd(ctx, self.d_res, self.emb_drop_mask, self.d_res_tmp, drop_p)
        cls_pos_add_bwd(
            ctx, self.d_res_tmp, self.d_patch_proj, self.grads.cls_token, self.grads.pos_embed, B, N, C
        )
        if has_bias:
            add_bias_bwd(ctx, self.d_patch_proj, self.grads.patch_b, B * N, C)
        matmul_tn(
            ctx, self.d_patch_proj, self.patches, self.grads.patch_w, C, pd, B * N, 1, True
        )
        ctx.synchronize()


def _compute_vit_grad_norm(ctx: DeviceContext, vit: ViT) raises -> Float32:
    var n_slots = 8 + vit.config.n_layer * 12
    var scratch = GpuTensor.zeros(ctx, n_slots)
    var s = 0
    grad_norm_sq_into(ctx, vit.grads.patch_w, scratch, s); s += 1
    grad_norm_sq_into(ctx, vit.grads.cls_token, scratch, s); s += 1
    grad_norm_sq_into(ctx, vit.grads.pos_embed, scratch, s); s += 1
    grad_norm_sq_into(ctx, vit.grads.ln_f_w, scratch, s); s += 1
    grad_norm_sq_into(ctx, vit.grads.head_w, scratch, s); s += 1
    if vit.config.bias:
        grad_norm_sq_into(ctx, vit.grads.patch_b, scratch, s); s += 1
        grad_norm_sq_into(ctx, vit.grads.ln_f_b, scratch, s); s += 1
        grad_norm_sq_into(ctx, vit.grads.head_b, scratch, s); s += 1
    for l in range(vit.config.n_layer):
        grad_norm_sq_into(ctx, vit.grads.blocks[l].ln1_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, vit.grads.blocks[l].c_attn_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, vit.grads.blocks[l].c_proj_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, vit.grads.blocks[l].ln2_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, vit.grads.blocks[l].mlp_fc_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, vit.grads.blocks[l].mlp_proj_w, scratch, s); s += 1
        if vit.config.bias:
            grad_norm_sq_into(ctx, vit.grads.blocks[l].ln1_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, vit.grads.blocks[l].c_attn_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, vit.grads.blocks[l].c_proj_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, vit.grads.blocks[l].ln2_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, vit.grads.blocks[l].mlp_fc_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, vit.grads.blocks[l].mlp_proj_b, scratch, s); s += 1
    var vals = scratch.to_host(ctx)
    var sum_sq = Float32(0.0)
    for i in range(s):
        sum_sq += vals[i]
    return sqrt(sum_sq)


def _scale_vit_grads(ctx: DeviceContext, mut vit: ViT, scale: Float32) raises:
    scale_tensor(ctx, vit.grads.patch_w, scale)
    scale_tensor(ctx, vit.grads.cls_token, scale)
    scale_tensor(ctx, vit.grads.pos_embed, scale)
    scale_tensor(ctx, vit.grads.ln_f_w, scale)
    scale_tensor(ctx, vit.grads.head_w, scale)
    if vit.config.bias:
        scale_tensor(ctx, vit.grads.patch_b, scale)
        scale_tensor(ctx, vit.grads.ln_f_b, scale)
        scale_tensor(ctx, vit.grads.head_b, scale)
    for l in range(vit.config.n_layer):
        scale_tensor(ctx, vit.grads.blocks[l].ln1_w, scale)
        scale_tensor(ctx, vit.grads.blocks[l].c_attn_w, scale)
        scale_tensor(ctx, vit.grads.blocks[l].c_proj_w, scale)
        scale_tensor(ctx, vit.grads.blocks[l].ln2_w, scale)
        scale_tensor(ctx, vit.grads.blocks[l].mlp_fc_w, scale)
        scale_tensor(ctx, vit.grads.blocks[l].mlp_proj_w, scale)
        if vit.config.bias:
            scale_tensor(ctx, vit.grads.blocks[l].ln1_b, scale)
            scale_tensor(ctx, vit.grads.blocks[l].c_attn_b, scale)
            scale_tensor(ctx, vit.grads.blocks[l].c_proj_b, scale)
            scale_tensor(ctx, vit.grads.blocks[l].ln2_b, scale)
            scale_tensor(ctx, vit.grads.blocks[l].mlp_fc_b, scale)
            scale_tensor(ctx, vit.grads.blocks[l].mlp_proj_b, scale)


def step_vit_adamw(
    ctx: DeviceContext,
    mut vit: ViT,
    mut opt: ViTAdamWState,
    lr: Float32,
    tc: TrainConfig,
    step: Int,
) raises:
    """Clip gradients and apply one AdamW step to all ViT parameters."""
    if tc.grad_clip > 0.0:
        var norm = _compute_vit_grad_norm(ctx, vit)
        if norm > tc.grad_clip:
            _scale_vit_grads(ctx, vit, tc.grad_clip / norm)

    var b1 = tc.beta1
    var b2 = tc.beta2
    var wd = tc.weight_decay
    var eps = Float32(1e-8)

    adamw_step(ctx, vit.params.patch_w, vit.grads.patch_w, opt.m.patch_w, opt.v.patch_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, vit.params.cls_token, vit.grads.cls_token, opt.m.cls_token, opt.v.cls_token, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, vit.params.pos_embed, vit.grads.pos_embed, opt.m.pos_embed, opt.v.pos_embed, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, vit.params.ln_f_w, vit.grads.ln_f_w, opt.m.ln_f_w, opt.v.ln_f_w, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, vit.params.head_w, vit.grads.head_w, opt.m.head_w, opt.v.head_w, lr, b1, b2, eps, wd, step)
    if vit.config.bias:
        adamw_step(ctx, vit.params.patch_b, vit.grads.patch_b, opt.m.patch_b, opt.v.patch_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, vit.params.ln_f_b, vit.grads.ln_f_b, opt.m.ln_f_b, opt.v.ln_f_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, vit.params.head_b, vit.grads.head_b, opt.m.head_b, opt.v.head_b, lr, b1, b2, eps, 0.0, step)

    for l in range(vit.config.n_layer):
        adamw_step(ctx, vit.params.blocks[l].ln1_w, vit.grads.blocks[l].ln1_w, opt.m.blocks[l].ln1_w, opt.v.blocks[l].ln1_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, vit.params.blocks[l].c_attn_w, vit.grads.blocks[l].c_attn_w, opt.m.blocks[l].c_attn_w, opt.v.blocks[l].c_attn_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, vit.params.blocks[l].c_proj_w, vit.grads.blocks[l].c_proj_w, opt.m.blocks[l].c_proj_w, opt.v.blocks[l].c_proj_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, vit.params.blocks[l].ln2_w, vit.grads.blocks[l].ln2_w, opt.m.blocks[l].ln2_w, opt.v.blocks[l].ln2_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, vit.params.blocks[l].mlp_fc_w, vit.grads.blocks[l].mlp_fc_w, opt.m.blocks[l].mlp_fc_w, opt.v.blocks[l].mlp_fc_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, vit.params.blocks[l].mlp_proj_w, vit.grads.blocks[l].mlp_proj_w, opt.m.blocks[l].mlp_proj_w, opt.v.blocks[l].mlp_proj_w, lr, b1, b2, eps, wd, step)
        if vit.config.bias:
            adamw_step(ctx, vit.params.blocks[l].ln1_b, vit.grads.blocks[l].ln1_b, opt.m.blocks[l].ln1_b, opt.v.blocks[l].ln1_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, vit.params.blocks[l].c_attn_b, vit.grads.blocks[l].c_attn_b, opt.m.blocks[l].c_attn_b, opt.v.blocks[l].c_attn_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, vit.params.blocks[l].c_proj_b, vit.grads.blocks[l].c_proj_b, opt.m.blocks[l].c_proj_b, opt.v.blocks[l].c_proj_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, vit.params.blocks[l].ln2_b, vit.grads.blocks[l].ln2_b, opt.m.blocks[l].ln2_b, opt.v.blocks[l].ln2_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, vit.params.blocks[l].mlp_fc_b, vit.grads.blocks[l].mlp_fc_b, opt.m.blocks[l].mlp_fc_b, opt.v.blocks[l].mlp_fc_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, vit.params.blocks[l].mlp_proj_b, vit.grads.blocks[l].mlp_proj_b, opt.m.blocks[l].mlp_proj_b, opt.v.blocks[l].mlp_proj_b, lr, b1, b2, eps, 0.0, step)
    ctx.synchronize()
