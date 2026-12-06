"""MLP-Mixer architecture on Apple Silicon Metal GPU (Tolstikhin et al. 2021, arXiv:2105.01601)."""

from std.math import ceildiv
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.config import TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import _init_normal_tensor, _init_ones_tensor
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn
from nanogpt.kernels.elementwise import add_into, add_inplace, add_bias_fwd, add_bias_bwd, gelu_fwd, gelu_bwd
from nanogpt.kernels.layernorm import layernorm_fwd, layernorm_bwd
from nanogpt.kernels.patch_embed import patchify_fwd
from nanogpt.kernels.loss import cross_entropy_fwd_bwd_inplace
from nanogpt.kernels.optimizer import adamw_step

comptime MIXER_BLOCK = 256


def _transpose_3d_kernel(
    src: Pointer[Float32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    D1: Int32,
    D2: Int32,
):
    """Transpose `[B, D1, D2]` -> `[B, D2, D1]`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var d1_i = Int(D1)
    var d2_i = Int(D2)
    var total = b_i * d1_i * d2_i
    if gid < total:
        var j = gid % d2_i
        var tmp = gid // d2_i
        var i = tmp % d1_i
        var b = tmp // d1_i
        dst[unsafe_offset = (b * d2_i + j) * d1_i + i] = src[unsafe_offset=gid]


def _mean_pool_fwd_kernel(
    seq: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var n_i = Int(N)
    var c_i = Int(C)
    if gid < b_i * c_i:
        var c = gid % c_i
        var b = gid // c_i
        var acc = Float32(0.0)
        for n in range(n_i):
            acc += seq[unsafe_offset = (b * n_i + n) * c_i + c]
        out_ptr[unsafe_offset=gid] = acc / Float32(n_i)


def _mean_pool_bwd_kernel(
    dout: Pointer[Float32, ImmutAnyOrigin],
    dseq: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    N: Int32,
    C: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var n_i = Int(N)
    var c_i = Int(C)
    if gid < b_i * n_i * c_i:
        var c = gid % c_i
        var bn = gid // c_i
        var b = bn // n_i
        dseq[unsafe_offset=gid] = dout[unsafe_offset = b * c_i + c] / Float32(n_i)


struct MLPMixerConfig(Copyable, Movable):
    var img_size: Int
    var patch_size: Int
    var in_chans: Int
    var num_classes: Int
    var n_layer: Int
    var n_embd: Int
    var token_mlp_dim: Int
    var channel_mlp_dim: Int

    def __init__(
        out self,
        img_size: Int = 32,
        patch_size: Int = 4,
        in_chans: Int = 3,
        num_classes: Int = 10,
        n_layer: Int = 4,
        n_embd: Int = 128,
        token_mlp_dim: Int = 64,
        channel_mlp_dim: Int = 256,
    ):
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.num_classes = num_classes
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.token_mlp_dim = token_mlp_dim
        self.channel_mlp_dim = channel_mlp_dim

    def num_patches(self) -> Int:
        var g = self.img_size // self.patch_size
        return g * g

    def patch_dim(self) -> Int:
        return self.patch_size * self.patch_size * self.in_chans


struct MixerBlockTensors(Movable):
    var ln1_w: GpuTensor
    var ln1_b: GpuTensor
    var tok_fc_w: GpuTensor
    var tok_fc_b: GpuTensor
    var tok_proj_w: GpuTensor
    var tok_proj_b: GpuTensor
    var ln2_w: GpuTensor
    var ln2_b: GpuTensor
    var ch_fc_w: GpuTensor
    var ch_fc_b: GpuTensor
    var ch_proj_w: GpuTensor
    var ch_proj_b: GpuTensor

    def __init__(
        out self,
        var ln1_w: GpuTensor, var ln1_b: GpuTensor,
        var tok_fc_w: GpuTensor, var tok_fc_b: GpuTensor,
        var tok_proj_w: GpuTensor, var tok_proj_b: GpuTensor,
        var ln2_w: GpuTensor, var ln2_b: GpuTensor,
        var ch_fc_w: GpuTensor, var ch_fc_b: GpuTensor,
        var ch_proj_w: GpuTensor, var ch_proj_b: GpuTensor,
    ):
        self.ln1_w = ln1_w^; self.ln1_b = ln1_b^
        self.tok_fc_w = tok_fc_w^; self.tok_fc_b = tok_fc_b^
        self.tok_proj_w = tok_proj_w^; self.tok_proj_b = tok_proj_b^
        self.ln2_w = ln2_w^; self.ln2_b = ln2_b^
        self.ch_fc_w = ch_fc_w^; self.ch_fc_b = ch_fc_b^
        self.ch_proj_w = ch_proj_w^; self.ch_proj_b = ch_proj_b^

    @staticmethod
    def zeros(ctx: DeviceContext, cfg: MLPMixerConfig) raises -> MixerBlockTensors:
        var N = cfg.num_patches()
        var C = cfg.n_embd
        var TD = cfg.token_mlp_dim
        var CD = cfg.channel_mlp_dim
        return MixerBlockTensors(
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, TD, N), GpuTensor.zeros(ctx, TD),
            GpuTensor.zeros(ctx, N, TD), GpuTensor.zeros(ctx, N),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, CD, C), GpuTensor.zeros(ctx, CD),
            GpuTensor.zeros(ctx, C, CD), GpuTensor.zeros(ctx, C),
        )


struct MixerParams(Movable):
    var patch_w: GpuTensor
    var patch_b: GpuTensor
    var blocks: List[MixerBlockTensors]
    var ln_f_w: GpuTensor
    var ln_f_b: GpuTensor
    var head_w: GpuTensor
    var head_b: GpuTensor

    def __init__(
        out self,
        var patch_w: GpuTensor, var patch_b: GpuTensor,
        var blocks: List[MixerBlockTensors],
        var ln_f_w: GpuTensor, var ln_f_b: GpuTensor,
        var head_w: GpuTensor, var head_b: GpuTensor,
    ):
        self.patch_w = patch_w^; self.patch_b = patch_b^
        self.blocks = blocks^
        self.ln_f_w = ln_f_w^; self.ln_f_b = ln_f_b^
        self.head_w = head_w^; self.head_b = head_b^

    @staticmethod
    def zeros(ctx: DeviceContext, cfg: MLPMixerConfig) raises -> MixerParams:
        var blocks = List[MixerBlockTensors]()
        for _ in range(cfg.n_layer):
            blocks.append(MixerBlockTensors.zeros(ctx, cfg))
        return MixerParams(
            GpuTensor.zeros(ctx, cfg.n_embd, cfg.patch_dim()),
            GpuTensor.zeros(ctx, cfg.n_embd),
            blocks^,
            GpuTensor.zeros(ctx, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.num_classes, cfg.n_embd),
            GpuTensor.zeros(ctx, cfg.num_classes),
        )


struct MixerBlockAct(Movable):
    var ln1_out: GpuTensor
    var ln1_mean: GpuTensor
    var ln1_rstd: GpuTensor
    var tok_in_t: GpuTensor
    var tok_fc: GpuTensor
    var tok_gelu: GpuTensor
    var res1: GpuTensor
    var ln2_out: GpuTensor
    var ln2_mean: GpuTensor
    var ln2_rstd: GpuTensor
    var ch_fc: GpuTensor
    var ch_gelu: GpuTensor
    var res2: GpuTensor

    def __init__(
        out self,
        var ln1_out: GpuTensor, var ln1_mean: GpuTensor, var ln1_rstd: GpuTensor,
        var tok_in_t: GpuTensor, var tok_fc: GpuTensor, var tok_gelu: GpuTensor,
        var res1: GpuTensor,
        var ln2_out: GpuTensor, var ln2_mean: GpuTensor, var ln2_rstd: GpuTensor,
        var ch_fc: GpuTensor, var ch_gelu: GpuTensor, var res2: GpuTensor,
    ):
        self.ln1_out = ln1_out^; self.ln1_mean = ln1_mean^; self.ln1_rstd = ln1_rstd^
        self.tok_in_t = tok_in_t^; self.tok_fc = tok_fc^; self.tok_gelu = tok_gelu^
        self.res1 = res1^
        self.ln2_out = ln2_out^; self.ln2_mean = ln2_mean^; self.ln2_rstd = ln2_rstd^
        self.ch_fc = ch_fc^; self.ch_gelu = ch_gelu^; self.res2 = res2^

    @staticmethod
    def zeros(ctx: DeviceContext, B: Int, cfg: MLPMixerConfig) raises -> MixerBlockAct:
        var N = cfg.num_patches()
        var BN = B * N
        var C = cfg.n_embd
        var BC = B * C
        return MixerBlockAct(
            GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN), GpuTensor.zeros(ctx, BN),
            GpuTensor.zeros(ctx, BC, N), GpuTensor.zeros(ctx, BC, cfg.token_mlp_dim), GpuTensor.zeros(ctx, BC, cfg.token_mlp_dim),
            GpuTensor.zeros(ctx, BN, C),
            GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN), GpuTensor.zeros(ctx, BN),
            GpuTensor.zeros(ctx, BN, cfg.channel_mlp_dim), GpuTensor.zeros(ctx, BN, cfg.channel_mlp_dim),
            GpuTensor.zeros(ctx, BN, C),
        )


struct MLPMixer(Movable):
    var config: MLPMixerConfig
    var batch_size: Int
    var params: MixerParams
    var grads: MixerParams
    var opt_m: MixerParams
    var opt_v: MixerParams
    var imgs_gpu: GpuTensor
    var patches: GpuTensor
    var patch_proj: GpuTensor
    var labels_gpu: DeviceBuffer[DType.int32]
    var acts: List[MixerBlockAct]
    var ln_f_out: GpuTensor
    var ln_f_mean: GpuTensor
    var ln_f_rstd: GpuTensor
    var pooled: GpuTensor
    var logits: GpuTensor
    var d_res: GpuTensor
    var d_res_tmp: GpuTensor
    var d_ln: GpuTensor
    var d_tok_fc: GpuTensor
    var d_tok_gelu: GpuTensor
    var d_tok_t: GpuTensor
    var d_ch_fc: GpuTensor
    var d_ch_gelu: GpuTensor
    var d_pooled: GpuTensor

    def __init__(
        out self, config: MLPMixerConfig, batch_size: Int,
        var params: MixerParams, var grads: MixerParams,
        var opt_m: MixerParams, var opt_v: MixerParams,
        var imgs_gpu: GpuTensor, var patches: GpuTensor, var patch_proj: GpuTensor,
        var labels_gpu: DeviceBuffer[DType.int32],
        var acts: List[MixerBlockAct],
        var ln_f_out: GpuTensor, var ln_f_mean: GpuTensor, var ln_f_rstd: GpuTensor,
        var pooled: GpuTensor, var logits: GpuTensor,
        var d_res: GpuTensor, var d_res_tmp: GpuTensor, var d_ln: GpuTensor,
        var d_tok_fc: GpuTensor, var d_tok_gelu: GpuTensor, var d_tok_t: GpuTensor,
        var d_ch_fc: GpuTensor, var d_ch_gelu: GpuTensor, var d_pooled: GpuTensor,
    ):
        self.config = config.copy(); self.batch_size = batch_size
        self.params = params^; self.grads = grads^
        self.opt_m = opt_m^; self.opt_v = opt_v^
        self.imgs_gpu = imgs_gpu^; self.patches = patches^; self.patch_proj = patch_proj^
        self.labels_gpu = labels_gpu^; self.acts = acts^
        self.ln_f_out = ln_f_out^; self.ln_f_mean = ln_f_mean^; self.ln_f_rstd = ln_f_rstd^
        self.pooled = pooled^; self.logits = logits^
        self.d_res = d_res^; self.d_res_tmp = d_res_tmp^; self.d_ln = d_ln^
        self.d_tok_fc = d_tok_fc^; self.d_tok_gelu = d_tok_gelu^; self.d_tok_t = d_tok_t^
        self.d_ch_fc = d_ch_fc^; self.d_ch_gelu = d_ch_gelu^; self.d_pooled = d_pooled^

    @staticmethod
    def create(ctx: DeviceContext, config: MLPMixerConfig, batch_size: Int) raises -> MLPMixer:
        var B = batch_size
        var N = config.num_patches()
        var BN = B * N
        var C = config.n_embd
        var BC = B * C
        var acts = List[MixerBlockAct]()
        for _ in range(config.n_layer):
            acts.append(MixerBlockAct.zeros(ctx, B, config))
        return MLPMixer(
            config, batch_size,
            MixerParams.zeros(ctx, config), MixerParams.zeros(ctx, config),
            MixerParams.zeros(ctx, config), MixerParams.zeros(ctx, config),
            GpuTensor.zeros(ctx, B, config.img_size, config.img_size, config.in_chans),
            GpuTensor.zeros(ctx, BN, config.patch_dim()),
            GpuTensor.zeros(ctx, BN, C),
            ctx.enqueue_create_buffer[DType.int32](B),
            acts^,
            GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN), GpuTensor.zeros(ctx, BN),
            GpuTensor.zeros(ctx, B, C), GpuTensor.zeros(ctx, B, config.num_classes),
            GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN, C), GpuTensor.zeros(ctx, BN, C),
            GpuTensor.zeros(ctx, BC, config.token_mlp_dim), GpuTensor.zeros(ctx, BC, config.token_mlp_dim),
            GpuTensor.zeros(ctx, BC, N),
            GpuTensor.zeros(ctx, BN, config.channel_mlp_dim), GpuTensor.zeros(ctx, BN, config.channel_mlp_dim),
            GpuTensor.zeros(ctx, B, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: UInt64) raises:
        var s = seed
        var std = Float32(0.02)
        _init_normal_tensor(ctx, self.params.patch_w, std, s)
        self.params.patch_b.zero_(ctx)
        _init_ones_tensor(ctx, self.params.ln_f_w)
        self.params.ln_f_b.zero_(ctx)
        _init_normal_tensor(ctx, self.params.head_w, std, s)
        self.params.head_b.zero_(ctx)
        for l in range(self.config.n_layer):
            _init_ones_tensor(ctx, self.params.blocks[l].ln1_w); self.params.blocks[l].ln1_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].tok_fc_w, std, s); self.params.blocks[l].tok_fc_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].tok_proj_w, std, s); self.params.blocks[l].tok_proj_b.zero_(ctx)
            _init_ones_tensor(ctx, self.params.blocks[l].ln2_w); self.params.blocks[l].ln2_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].ch_fc_w, std, s); self.params.blocks[l].ch_fc_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].ch_proj_w, std, s); self.params.blocks[l].ch_proj_b.zero_(ctx)

    def zero_grad(mut self, ctx: DeviceContext) raises:
        self.grads.patch_w.zero_(ctx); self.grads.patch_b.zero_(ctx)
        self.grads.ln_f_w.zero_(ctx); self.grads.ln_f_b.zero_(ctx)
        self.grads.head_w.zero_(ctx); self.grads.head_b.zero_(ctx)
        for l in range(self.config.n_layer):
            self.grads.blocks[l].ln1_w.zero_(ctx); self.grads.blocks[l].ln1_b.zero_(ctx)
            self.grads.blocks[l].tok_fc_w.zero_(ctx); self.grads.blocks[l].tok_fc_b.zero_(ctx)
            self.grads.blocks[l].tok_proj_w.zero_(ctx); self.grads.blocks[l].tok_proj_b.zero_(ctx)
            self.grads.blocks[l].ln2_w.zero_(ctx); self.grads.blocks[l].ln2_b.zero_(ctx)
            self.grads.blocks[l].ch_fc_w.zero_(ctx); self.grads.blocks[l].ch_fc_b.zero_(ctx)
            self.grads.blocks[l].ch_proj_w.zero_(ctx); self.grads.blocks[l].ch_proj_b.zero_(ctx)

    def forward(mut self, ctx: DeviceContext, imgs: List[Float32], labels: List[Int32]) raises -> Float32:
        var B = self.batch_size
        var N = self.config.num_patches()
        var BN = B * N
        var C = self.config.n_embd
        var BC = B * C
        var TD = self.config.token_mlp_dim
        var CD = self.config.channel_mlp_dim
        var K = self.config.num_classes

        var h_imgs = ctx.enqueue_create_host_buffer[DType.float32](len(imgs))
        for i in range(len(imgs)):
            h_imgs[i] = imgs[i]
        ctx.enqueue_copy(self.imgs_gpu.device_buffer, h_imgs)
        var h_lbl = ctx.enqueue_create_host_buffer[DType.int32](B)
        for i in range(B):
            h_lbl[i] = labels[i]
        ctx.enqueue_copy(self.labels_gpu, h_lbl)
        ctx.synchronize()

        patchify_fwd(ctx, self.imgs_gpu, self.patches, B, self.config.img_size, self.config.patch_size, self.config.in_chans)
        matmul_nt(ctx, self.patches, self.params.patch_w, self.patch_proj, BN, C, self.config.patch_dim())
        add_bias_fwd(ctx, self.patch_proj, self.params.patch_b, BN, C)

        for l in range(self.config.n_layer):
            if l == 0:
                ctx.enqueue_copy(self.acts[l].res2.device_buffer, self.patch_proj.device_buffer)
            else:
                ctx.enqueue_copy(self.acts[l].res2.device_buffer, self.acts[l - 1].res2.device_buffer)

            # 1. Token-mixing MLP
            layernorm_fwd(
                ctx, self.acts[l].res2, self.params.blocks[l].ln1_w, self.params.blocks[l].ln1_b,
                self.acts[l].ln1_out, self.acts[l].ln1_mean, self.acts[l].ln1_rstd, BN, C, 1e-5, True,
            )
            ctx.enqueue_function[_transpose_3d_kernel](
                self.acts[l].ln1_out.device_buffer, self.acts[l].tok_in_t.device_buffer,
                Int32(B), Int32(N), Int32(C), grid_dim=ceildiv(BN * C, MIXER_BLOCK), block_dim=MIXER_BLOCK,
            )
            matmul_nt(ctx, self.acts[l].tok_in_t, self.params.blocks[l].tok_fc_w, self.acts[l].tok_fc, BC, TD, N)
            add_bias_fwd(ctx, self.acts[l].tok_fc, self.params.blocks[l].tok_fc_b, BC, TD)
            gelu_fwd(ctx, self.acts[l].tok_fc, self.acts[l].tok_gelu)
            matmul_nt(ctx, self.acts[l].tok_gelu, self.params.blocks[l].tok_proj_w, self.d_tok_t, BC, N, TD)
            add_bias_fwd(ctx, self.d_tok_t, self.params.blocks[l].tok_proj_b, BC, N)
            ctx.enqueue_function[_transpose_3d_kernel](
                self.d_tok_t.device_buffer, self.d_res_tmp.device_buffer,
                Int32(B), Int32(C), Int32(N), grid_dim=ceildiv(BN * C, MIXER_BLOCK), block_dim=MIXER_BLOCK,
            )
            add_into(ctx, self.acts[l].res2, self.d_res_tmp, self.acts[l].res1)

            # 2. Channel-mixing MLP
            layernorm_fwd(
                ctx, self.acts[l].res1, self.params.blocks[l].ln2_w, self.params.blocks[l].ln2_b,
                self.acts[l].ln2_out, self.acts[l].ln2_mean, self.acts[l].ln2_rstd, BN, C, 1e-5, True,
            )
            matmul_nt(ctx, self.acts[l].ln2_out, self.params.blocks[l].ch_fc_w, self.acts[l].ch_fc, BN, CD, C)
            add_bias_fwd(ctx, self.acts[l].ch_fc, self.params.blocks[l].ch_fc_b, BN, CD)
            gelu_fwd(ctx, self.acts[l].ch_fc, self.acts[l].ch_gelu)
            matmul_nt(ctx, self.acts[l].ch_gelu, self.params.blocks[l].ch_proj_w, self.d_res_tmp, BN, C, CD)
            add_bias_fwd(ctx, self.d_res_tmp, self.params.blocks[l].ch_proj_b, BN, C)
            add_into(ctx, self.acts[l].res1, self.d_res_tmp, self.acts[l].res2)

        var last_idx = self.config.n_layer - 1
        layernorm_fwd(
            ctx, self.acts[last_idx].res2, self.params.ln_f_w, self.params.ln_f_b,
            self.ln_f_out, self.ln_f_mean, self.ln_f_rstd, BN, C, 1e-5, True,
        )
        ctx.enqueue_function[_mean_pool_fwd_kernel](
            self.ln_f_out.device_buffer, self.pooled.device_buffer, Int32(B), Int32(N), Int32(C),
            grid_dim=ceildiv(BC, MIXER_BLOCK), block_dim=MIXER_BLOCK,
        )
        matmul_nt(ctx, self.pooled, self.params.head_w, self.logits, B, K, C)
        add_bias_fwd(ctx, self.logits, self.params.head_b, B, K)
        return cross_entropy_fwd_bwd_inplace(ctx, self.logits, self.labels_gpu, B, 1, K)

    def backward(mut self, ctx: DeviceContext) raises:
        var B = self.batch_size
        var N = self.config.num_patches()
        var BN = B * N
        var C = self.config.n_embd
        var BC = B * C
        var TD = self.config.token_mlp_dim
        var CD = self.config.channel_mlp_dim
        var K = self.config.num_classes

        add_bias_bwd(ctx, self.logits, self.grads.head_b, B, K)
        matmul_nn(ctx, self.logits, self.params.head_w, self.d_pooled, B, C, K)
        matmul_tn(ctx, self.logits, self.pooled, self.grads.head_w, K, C, B, 1, True)

        ctx.enqueue_function[_mean_pool_bwd_kernel](
            self.d_pooled.device_buffer, self.d_ln.device_buffer, Int32(B), Int32(N), Int32(C),
            grid_dim=ceildiv(BN * C, MIXER_BLOCK), block_dim=MIXER_BLOCK,
        )
        var last_idx = self.config.n_layer - 1
        layernorm_bwd(
            ctx, self.d_ln, self.acts[last_idx].res2, self.params.ln_f_w,
            self.ln_f_mean, self.ln_f_rstd, self.d_res, self.grads.ln_f_w, self.grads.ln_f_b, BN, C, True,
        )

        for rev in range(self.config.n_layer):
            var l = self.config.n_layer - 1 - rev

            add_bias_bwd(ctx, self.d_res, self.grads.blocks[l].ch_proj_b, BN, C)
            matmul_nn(ctx, self.d_res, self.params.blocks[l].ch_proj_w, self.d_ch_gelu, BN, CD, C)
            matmul_tn(ctx, self.d_res, self.acts[l].ch_gelu, self.grads.blocks[l].ch_proj_w, C, CD, BN, 1, True)
            gelu_bwd(ctx, self.acts[l].ch_fc, self.d_ch_gelu, self.d_ch_fc)
            add_bias_bwd(ctx, self.d_ch_fc, self.grads.blocks[l].ch_fc_b, BN, CD)
            matmul_nn(ctx, self.d_ch_fc, self.params.blocks[l].ch_fc_w, self.d_ln, BN, C, CD)
            matmul_tn(ctx, self.d_ch_fc, self.acts[l].ln2_out, self.grads.blocks[l].ch_fc_w, CD, C, BN, 1, True)
            layernorm_bwd(
                ctx, self.d_ln, self.acts[l].res1, self.params.blocks[l].ln2_w,
                self.acts[l].ln2_mean, self.acts[l].ln2_rstd, self.d_res_tmp,
                self.grads.blocks[l].ln2_w, self.grads.blocks[l].ln2_b, BN, C, True,
            )
            add_inplace(ctx, self.d_res, self.d_res_tmp)

            ctx.enqueue_function[_transpose_3d_kernel](
                self.d_res.device_buffer, self.d_tok_t.device_buffer,
                Int32(B), Int32(N), Int32(C), grid_dim=ceildiv(BN * C, MIXER_BLOCK), block_dim=MIXER_BLOCK,
            )
            add_bias_bwd(ctx, self.d_tok_t, self.grads.blocks[l].tok_proj_b, BC, N)
            matmul_nn(ctx, self.d_tok_t, self.params.blocks[l].tok_proj_w, self.d_tok_gelu, BC, TD, N)
            matmul_tn(ctx, self.d_tok_t, self.acts[l].tok_gelu, self.grads.blocks[l].tok_proj_w, N, TD, BC, 1, True)
            gelu_bwd(ctx, self.acts[l].tok_fc, self.d_tok_gelu, self.d_tok_fc)
            add_bias_bwd(ctx, self.d_tok_fc, self.grads.blocks[l].tok_fc_b, BC, TD)
            matmul_nn(ctx, self.d_tok_fc, self.params.blocks[l].tok_fc_w, self.d_tok_t, BC, N, TD)
            matmul_tn(ctx, self.d_tok_fc, self.acts[l].tok_in_t, self.grads.blocks[l].tok_fc_w, TD, N, BC, 1, True)
            ctx.enqueue_function[_transpose_3d_kernel](
                self.d_tok_t.device_buffer, self.d_ln.device_buffer,
                Int32(B), Int32(C), Int32(N), grid_dim=ceildiv(BN * C, MIXER_BLOCK), block_dim=MIXER_BLOCK,
            )

            if l == 0:
                layernorm_bwd(
                    ctx, self.d_ln, self.patch_proj, self.params.blocks[l].ln1_w,
                    self.acts[l].ln1_mean, self.acts[l].ln1_rstd, self.d_res_tmp,
                    self.grads.blocks[l].ln1_w, self.grads.blocks[l].ln1_b, BN, C, True,
                )
            else:
                layernorm_bwd(
                    ctx, self.d_ln, self.acts[l - 1].res2, self.params.blocks[l].ln1_w,
                    self.acts[l].ln1_mean, self.acts[l].ln1_rstd, self.d_res_tmp,
                    self.grads.blocks[l].ln1_w, self.grads.blocks[l].ln1_b, BN, C, True,
                )
            add_inplace(ctx, self.d_res, self.d_res_tmp)

        add_bias_bwd(ctx, self.d_res, self.grads.patch_b, BN, C)
        matmul_tn(ctx, self.d_res, self.patches, self.grads.patch_w, C, self.config.patch_dim(), BN, 1, True)
        ctx.synchronize()


def step_mixer_adamw(
    ctx: DeviceContext, mut m: MLPMixer, lr: Float32, tc: TrainConfig, step: Int
) raises:
    var b1 = tc.beta1; var b2 = tc.beta2; var wd = tc.weight_decay; var eps = Float32(1e-8)
    adamw_step(ctx, m.params.patch_w, m.grads.patch_w, m.opt_m.patch_w, m.opt_v.patch_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, m.params.patch_b, m.grads.patch_b, m.opt_m.patch_b, m.opt_v.patch_b, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, m.params.ln_f_w, m.grads.ln_f_w, m.opt_m.ln_f_w, m.opt_v.ln_f_w, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, m.params.ln_f_b, m.grads.ln_f_b, m.opt_m.ln_f_b, m.opt_v.ln_f_b, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, m.params.head_w, m.grads.head_w, m.opt_m.head_w, m.opt_v.head_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, m.params.head_b, m.grads.head_b, m.opt_m.head_b, m.opt_v.head_b, lr, b1, b2, eps, 0.0, step)
    for l in range(m.config.n_layer):
        adamw_step(ctx, m.params.blocks[l].ln1_w, m.grads.blocks[l].ln1_w, m.opt_m.blocks[l].ln1_w, m.opt_v.blocks[l].ln1_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, m.params.blocks[l].ln1_b, m.grads.blocks[l].ln1_b, m.opt_m.blocks[l].ln1_b, m.opt_v.blocks[l].ln1_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, m.params.blocks[l].tok_fc_w, m.grads.blocks[l].tok_fc_w, m.opt_m.blocks[l].tok_fc_w, m.opt_v.blocks[l].tok_fc_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, m.params.blocks[l].tok_fc_b, m.grads.blocks[l].tok_fc_b, m.opt_m.blocks[l].tok_fc_b, m.opt_v.blocks[l].tok_fc_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, m.params.blocks[l].tok_proj_w, m.grads.blocks[l].tok_proj_w, m.opt_m.blocks[l].tok_proj_w, m.opt_v.blocks[l].tok_proj_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, m.params.blocks[l].tok_proj_b, m.grads.blocks[l].tok_proj_b, m.opt_m.blocks[l].tok_proj_b, m.opt_v.blocks[l].tok_proj_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, m.params.blocks[l].ln2_w, m.grads.blocks[l].ln2_w, m.opt_m.blocks[l].ln2_w, m.opt_v.blocks[l].ln2_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, m.params.blocks[l].ln2_b, m.grads.blocks[l].ln2_b, m.opt_m.blocks[l].ln2_b, m.opt_v.blocks[l].ln2_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, m.params.blocks[l].ch_fc_w, m.grads.blocks[l].ch_fc_w, m.opt_m.blocks[l].ch_fc_w, m.opt_v.blocks[l].ch_fc_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, m.params.blocks[l].ch_fc_b, m.grads.blocks[l].ch_fc_b, m.opt_m.blocks[l].ch_fc_b, m.opt_v.blocks[l].ch_fc_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, m.params.blocks[l].ch_proj_w, m.grads.blocks[l].ch_proj_w, m.opt_m.blocks[l].ch_proj_w, m.opt_v.blocks[l].ch_proj_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, m.params.blocks[l].ch_proj_b, m.grads.blocks[l].ch_proj_b, m.opt_m.blocks[l].ch_proj_b, m.opt_v.blocks[l].ch_proj_b, lr, b1, b2, eps, 0.0, step)
    ctx.synchronize()
