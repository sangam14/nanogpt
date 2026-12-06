"""ResNet architecture on Apple Silicon Metal GPU (He et al. 2015, arXiv:1512.03385).

Uses 3x3 convolutions (via `im2col_3x3` + register-blocked `matmul`),
LayerNorm (channel-wise on NHWC), ReLU, residual skip connections, and
global average pooling.
"""

from std.math import ceildiv
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.config import TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import _init_normal_tensor, _init_ones_tensor
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn
from nanogpt.kernels.elementwise import add_into, add_inplace, add_bias_fwd, add_bias_bwd
from nanogpt.kernels.layernorm import layernorm_fwd, layernorm_bwd
from nanogpt.architectures.mlp_mixer import _mean_pool_fwd_kernel, _mean_pool_bwd_kernel
from nanogpt.kernels.loss import cross_entropy_fwd_bwd_inplace
from nanogpt.kernels.optimizer import adamw_step

comptime RN_BLOCK = 256


def _im2col_3x3_kernel(
    imgs: Pointer[Float32, ImmutAnyOrigin],
    col: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    H: Int32,
    C: Int32,
):
    """Pack `[B, H, H, C]` into `[B*H*H, 9*C]` with 3x3 kernel, padding=1."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var h_i = Int(H)
    var c_i = Int(C)
    var total = b_i * h_i * h_i * 9 * c_i
    if gid < total:
        var c = gid % c_i
        var tmp = gid // c_i
        var k_idx = tmp % 9
        var bhw = tmp // 9
        var x = bhw % h_i
        tmp = bhw // h_i
        var y = tmp % h_i
        var b = tmp // h_i

        var ky = k_idx // 3 - 1
        var kx = k_idx % 3 - 1
        var iy = y + ky
        var ix = x + kx
        if iy >= 0 and iy < h_i and ix >= 0 and ix < h_i:
            col[unsafe_offset=gid] = imgs[unsafe_offset = ((b * h_i + iy) * h_i + ix) * c_i + c]
        else:
            col[unsafe_offset=gid] = 0.0


def _col2im_3x3_kernel(
    dcol: Pointer[Float32, ImmutAnyOrigin],
    dimgs: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    H: Int32,
    C: Int32,
):
    """Inverse of `_im2col_3x3_kernel`: gather gradients for each `[b, y, x, c]`."""
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var h_i = Int(H)
    var c_i = Int(C)
    var total = b_i * h_i * h_i * c_i
    if gid < total:
        var c = gid % c_i
        var tmp = gid // c_i
        var x = tmp % h_i
        tmp //= h_i
        var y = tmp % h_i
        var b = tmp // h_i

        var acc = Float32(0.0)
        for k_idx in range(9):
            var ky = k_idx // 3 - 1
            var kx = k_idx % 3 - 1
            var oy = y - ky
            var ox = x - kx
            if oy >= 0 and oy < h_i and ox >= 0 and ox < h_i:
                var col_row = (b * h_i + oy) * h_i + ox
                acc += dcol[unsafe_offset = (col_row * 9 + k_idx) * c_i + c]
        dimgs[unsafe_offset=gid] = acc


def _relu_fwd_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        var v = x[unsafe_offset=idx]
        out_ptr[unsafe_offset=idx] = v if v > 0.0 else Float32(0.0)


def _relu_bwd_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    dout: Pointer[Float32, ImmutAnyOrigin],
    dx: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        dx[unsafe_offset=idx] = dout[unsafe_offset=idx] if x[unsafe_offset=idx] > 0.0 else Float32(0.0)


struct ResNetConfig(Copyable, Movable):
    var img_size: Int
    var in_chans: Int
    var num_classes: Int
    var n_blocks: Int
    var channels: Int

    def __init__(
        out self,
        img_size: Int = 32,
        in_chans: Int = 3,
        num_classes: Int = 10,
        n_blocks: Int = 3,
        channels: Int = 64,
    ):
        self.img_size = img_size
        self.in_chans = in_chans
        self.num_classes = num_classes
        self.n_blocks = n_blocks
        self.channels = channels


struct ResBlockTensors(Movable):
    var conv1_w: GpuTensor
    var conv1_b: GpuTensor
    var ln1_w: GpuTensor
    var ln1_b: GpuTensor
    var conv2_w: GpuTensor
    var conv2_b: GpuTensor
    var ln2_w: GpuTensor
    var ln2_b: GpuTensor

    def __init__(
        out self,
        var conv1_w: GpuTensor, var conv1_b: GpuTensor,
        var ln1_w: GpuTensor, var ln1_b: GpuTensor,
        var conv2_w: GpuTensor, var conv2_b: GpuTensor,
        var ln2_w: GpuTensor, var ln2_b: GpuTensor,
    ):
        self.conv1_w = conv1_w^; self.conv1_b = conv1_b^
        self.ln1_w = ln1_w^; self.ln1_b = ln1_b^
        self.conv2_w = conv2_w^; self.conv2_b = conv2_b^
        self.ln2_w = ln2_w^; self.ln2_b = ln2_b^

    @staticmethod
    def zeros(ctx: DeviceContext, C: Int) raises -> ResBlockTensors:
        return ResBlockTensors(
            GpuTensor.zeros(ctx, C, 9 * C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C, 9 * C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
        )


struct ResNetParams(Movable):
    var stem_w: GpuTensor
    var stem_b: GpuTensor
    var blocks: List[ResBlockTensors]
    var head_w: GpuTensor
    var head_b: GpuTensor

    def __init__(
        out self,
        var stem_w: GpuTensor, var stem_b: GpuTensor,
        var blocks: List[ResBlockTensors],
        var head_w: GpuTensor, var head_b: GpuTensor,
    ):
        self.stem_w = stem_w^; self.stem_b = stem_b^
        self.blocks = blocks^
        self.head_w = head_w^; self.head_b = head_b^

    @staticmethod
    def zeros(ctx: DeviceContext, cfg: ResNetConfig) raises -> ResNetParams:
        var C = cfg.channels
        var blocks = List[ResBlockTensors]()
        for _ in range(cfg.n_blocks):
            blocks.append(ResBlockTensors.zeros(ctx, C))
        return ResNetParams(
            GpuTensor.zeros(ctx, C, 9 * cfg.in_chans), GpuTensor.zeros(ctx, C),
            blocks^,
            GpuTensor.zeros(ctx, cfg.num_classes, C), GpuTensor.zeros(ctx, cfg.num_classes),
        )


struct ResBlockAct(Movable):
    var col1: GpuTensor
    var conv1_out: GpuTensor
    var ln1_out: GpuTensor
    var ln1_mean: GpuTensor
    var ln1_rstd: GpuTensor
    var relu1_out: GpuTensor
    var col2: GpuTensor
    var conv2_out: GpuTensor
    var ln2_out: GpuTensor
    var ln2_mean: GpuTensor
    var ln2_rstd: GpuTensor
    var pre_relu2: GpuTensor
    var out_act: GpuTensor

    def __init__(
        out self,
        var col1: GpuTensor, var conv1_out: GpuTensor,
        var ln1_out: GpuTensor, var ln1_mean: GpuTensor, var ln1_rstd: GpuTensor,
        var relu1_out: GpuTensor, var col2: GpuTensor, var conv2_out: GpuTensor,
        var ln2_out: GpuTensor, var ln2_mean: GpuTensor, var ln2_rstd: GpuTensor,
        var pre_relu2: GpuTensor, var out_act: GpuTensor,
    ):
        self.col1 = col1^; self.conv1_out = conv1_out^
        self.ln1_out = ln1_out^; self.ln1_mean = ln1_mean^; self.ln1_rstd = ln1_rstd^
        self.relu1_out = relu1_out^; self.col2 = col2^; self.conv2_out = conv2_out^
        self.ln2_out = ln2_out^; self.ln2_mean = ln2_mean^; self.ln2_rstd = ln2_rstd^
        self.pre_relu2 = pre_relu2^; self.out_act = out_act^

    @staticmethod
    def zeros(ctx: DeviceContext, BHW: Int, C: Int) raises -> ResBlockAct:
        return ResBlockAct(
            GpuTensor.zeros(ctx, BHW, 9 * C), GpuTensor.zeros(ctx, BHW, C),
            GpuTensor.zeros(ctx, BHW, C), GpuTensor.zeros(ctx, BHW), GpuTensor.zeros(ctx, BHW),
            GpuTensor.zeros(ctx, BHW, C), GpuTensor.zeros(ctx, BHW, 9 * C), GpuTensor.zeros(ctx, BHW, C),
            GpuTensor.zeros(ctx, BHW, C), GpuTensor.zeros(ctx, BHW), GpuTensor.zeros(ctx, BHW),
            GpuTensor.zeros(ctx, BHW, C), GpuTensor.zeros(ctx, BHW, C),
        )


struct ResNet(Movable):
    var config: ResNetConfig
    var batch_size: Int
    var params: ResNetParams
    var grads: ResNetParams
    var opt_m: ResNetParams
    var opt_v: ResNetParams
    var imgs_gpu: GpuTensor
    var stem_col: GpuTensor
    var stem_pre: GpuTensor
    var stem_out: GpuTensor
    var labels_gpu: DeviceBuffer[DType.int32]
    var acts: List[ResBlockAct]
    var pooled: GpuTensor
    var logits: GpuTensor
    var d_act: GpuTensor
    var d_tmp: GpuTensor
    var d_ln: GpuTensor
    var d_col: GpuTensor
    var d_pooled: GpuTensor

    def __init__(
        out self, config: ResNetConfig, batch_size: Int,
        var params: ResNetParams, var grads: ResNetParams,
        var opt_m: ResNetParams, var opt_v: ResNetParams,
        var imgs_gpu: GpuTensor, var stem_col: GpuTensor, var stem_pre: GpuTensor, var stem_out: GpuTensor,
        var labels_gpu: DeviceBuffer[DType.int32],
        var acts: List[ResBlockAct],
        var pooled: GpuTensor, var logits: GpuTensor,
        var d_act: GpuTensor, var d_tmp: GpuTensor, var d_ln: GpuTensor,
        var d_col: GpuTensor, var d_pooled: GpuTensor,
    ):
        self.config = config.copy(); self.batch_size = batch_size
        self.params = params^; self.grads = grads^; self.opt_m = opt_m^; self.opt_v = opt_v^
        self.imgs_gpu = imgs_gpu^; self.stem_col = stem_col^; self.stem_pre = stem_pre^; self.stem_out = stem_out^
        self.labels_gpu = labels_gpu^; self.acts = acts^
        self.pooled = pooled^; self.logits = logits^
        self.d_act = d_act^; self.d_tmp = d_tmp^; self.d_ln = d_ln^
        self.d_col = d_col^; self.d_pooled = d_pooled^

    @staticmethod
    def create(ctx: DeviceContext, config: ResNetConfig, batch_size: Int) raises -> ResNet:
        var B = batch_size
        var H = config.img_size
        var BHW = B * H * H
        var C = config.channels
        var acts = List[ResBlockAct]()
        for _ in range(config.n_blocks):
            acts.append(ResBlockAct.zeros(ctx, BHW, C))
        return ResNet(
            config, batch_size,
            ResNetParams.zeros(ctx, config), ResNetParams.zeros(ctx, config),
            ResNetParams.zeros(ctx, config), ResNetParams.zeros(ctx, config),
            GpuTensor.zeros(ctx, B, H, H, config.in_chans),
            GpuTensor.zeros(ctx, BHW, 9 * config.in_chans),
            GpuTensor.zeros(ctx, BHW, C),
            GpuTensor.zeros(ctx, BHW, C),
            ctx.enqueue_create_buffer[DType.int32](B),
            acts^,
            GpuTensor.zeros(ctx, B, C), GpuTensor.zeros(ctx, B, config.num_classes),
            GpuTensor.zeros(ctx, BHW, C), GpuTensor.zeros(ctx, BHW, C), GpuTensor.zeros(ctx, BHW, C),
            GpuTensor.zeros(ctx, BHW, 9 * C), GpuTensor.zeros(ctx, B, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: UInt64) raises:
        var s = seed; var std = Float32(0.05)
        _init_normal_tensor(ctx, self.params.stem_w, std, s); self.params.stem_b.zero_(ctx)
        _init_normal_tensor(ctx, self.params.head_w, std, s); self.params.head_b.zero_(ctx)
        for l in range(self.config.n_blocks):
            _init_normal_tensor(ctx, self.params.blocks[l].conv1_w, std, s); self.params.blocks[l].conv1_b.zero_(ctx)
            _init_ones_tensor(ctx, self.params.blocks[l].ln1_w); self.params.blocks[l].ln1_b.zero_(ctx)
            _init_normal_tensor(ctx, self.params.blocks[l].conv2_w, std, s); self.params.blocks[l].conv2_b.zero_(ctx)
            _init_ones_tensor(ctx, self.params.blocks[l].ln2_w); self.params.blocks[l].ln2_b.zero_(ctx)

    def zero_grad(mut self, ctx: DeviceContext) raises:
        self.grads.stem_w.zero_(ctx); self.grads.stem_b.zero_(ctx)
        self.grads.head_w.zero_(ctx); self.grads.head_b.zero_(ctx)
        for l in range(self.config.n_blocks):
            self.grads.blocks[l].conv1_w.zero_(ctx); self.grads.blocks[l].conv1_b.zero_(ctx)
            self.grads.blocks[l].ln1_w.zero_(ctx); self.grads.blocks[l].ln1_b.zero_(ctx)
            self.grads.blocks[l].conv2_w.zero_(ctx); self.grads.blocks[l].conv2_b.zero_(ctx)
            self.grads.blocks[l].ln2_w.zero_(ctx); self.grads.blocks[l].ln2_b.zero_(ctx)

    def forward(mut self, ctx: DeviceContext, imgs: List[Float32], labels: List[Int32]) raises -> Float32:
        var B = self.batch_size; var H = self.config.img_size; var HW = H * H; var BHW = B * HW
        var C = self.config.channels; var K = self.config.num_classes

        var h_imgs = ctx.enqueue_create_host_buffer[DType.float32](len(imgs))
        for i in range(len(imgs)):
            h_imgs[i] = imgs[i]
        ctx.enqueue_copy(self.imgs_gpu.device_buffer, h_imgs)
        var h_lbl = ctx.enqueue_create_host_buffer[DType.int32](B)
        for i in range(B):
            h_lbl[i] = labels[i]
        ctx.enqueue_copy(self.labels_gpu, h_lbl)
        ctx.synchronize()

        # Stem 3x3 conv + ReLU
        ctx.enqueue_function[_im2col_3x3_kernel](
            self.imgs_gpu.device_buffer, self.stem_col.device_buffer,
            Int32(B), Int32(H), Int32(self.config.in_chans),
            grid_dim=ceildiv(BHW * 9 * self.config.in_chans, RN_BLOCK), block_dim=RN_BLOCK,
        )
        matmul_nt(ctx, self.stem_col, self.params.stem_w, self.stem_pre, BHW, C, 9 * self.config.in_chans)
        add_bias_fwd(ctx, self.stem_pre, self.params.stem_b, BHW, C)
        ctx.enqueue_function[_relu_fwd_kernel](
            self.stem_pre.device_buffer, self.stem_out.device_buffer, Int32(BHW * C),
            grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
        )

        # Residual blocks
        for l in range(self.config.n_blocks):
            if l == 0:
                ctx.enqueue_function[_im2col_3x3_kernel](
                    self.stem_out.device_buffer, self.acts[l].col1.device_buffer,
                    Int32(B), Int32(H), Int32(C), grid_dim=ceildiv(BHW * 9 * C, RN_BLOCK), block_dim=RN_BLOCK,
                )
            else:
                ctx.enqueue_function[_im2col_3x3_kernel](
                    self.acts[l - 1].out_act.device_buffer, self.acts[l].col1.device_buffer,
                    Int32(B), Int32(H), Int32(C), grid_dim=ceildiv(BHW * 9 * C, RN_BLOCK), block_dim=RN_BLOCK,
                )
            matmul_nt(ctx, self.acts[l].col1, self.params.blocks[l].conv1_w, self.acts[l].conv1_out, BHW, C, 9 * C)
            add_bias_fwd(ctx, self.acts[l].conv1_out, self.params.blocks[l].conv1_b, BHW, C)
            layernorm_fwd(
                ctx, self.acts[l].conv1_out, self.params.blocks[l].ln1_w, self.params.blocks[l].ln1_b,
                self.acts[l].ln1_out, self.acts[l].ln1_mean, self.acts[l].ln1_rstd, BHW, C, 1e-5, True,
            )
            ctx.enqueue_function[_relu_fwd_kernel](
                self.acts[l].ln1_out.device_buffer, self.acts[l].relu1_out.device_buffer, Int32(BHW * C),
                grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
            )

            ctx.enqueue_function[_im2col_3x3_kernel](
                self.acts[l].relu1_out.device_buffer, self.acts[l].col2.device_buffer,
                Int32(B), Int32(H), Int32(C), grid_dim=ceildiv(BHW * 9 * C, RN_BLOCK), block_dim=RN_BLOCK,
            )
            matmul_nt(ctx, self.acts[l].col2, self.params.blocks[l].conv2_w, self.acts[l].conv2_out, BHW, C, 9 * C)
            add_bias_fwd(ctx, self.acts[l].conv2_out, self.params.blocks[l].conv2_b, BHW, C)
            layernorm_fwd(
                ctx, self.acts[l].conv2_out, self.params.blocks[l].ln2_w, self.params.blocks[l].ln2_b,
                self.acts[l].ln2_out, self.acts[l].ln2_mean, self.acts[l].ln2_rstd, BHW, C, 1e-5, True,
            )
            if l == 0:
                add_into(ctx, self.stem_out, self.acts[l].ln2_out, self.acts[l].pre_relu2)
            else:
                add_into(ctx, self.acts[l - 1].out_act, self.acts[l].ln2_out, self.acts[l].pre_relu2)
            ctx.enqueue_function[_relu_fwd_kernel](
                self.acts[l].pre_relu2.device_buffer, self.acts[l].out_act.device_buffer, Int32(BHW * C),
                grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
            )

        var last_idx = self.config.n_blocks - 1
        ctx.enqueue_function[_mean_pool_fwd_kernel](
            self.acts[last_idx].out_act.device_buffer, self.pooled.device_buffer, Int32(B), Int32(HW), Int32(C),
            grid_dim=ceildiv(B * C, RN_BLOCK), block_dim=RN_BLOCK,
        )
        matmul_nt(ctx, self.pooled, self.params.head_w, self.logits, B, K, C)
        add_bias_fwd(ctx, self.logits, self.params.head_b, B, K)
        return cross_entropy_fwd_bwd_inplace(ctx, self.logits, self.labels_gpu, B, 1, K)

    def backward(mut self, ctx: DeviceContext) raises:
        var B = self.batch_size; var H = self.config.img_size; var HW = H * H; var BHW = B * HW
        var C = self.config.channels; var K = self.config.num_classes

        add_bias_bwd(ctx, self.logits, self.grads.head_b, B, K)
        matmul_nn(ctx, self.logits, self.params.head_w, self.d_pooled, B, C, K)
        matmul_tn(ctx, self.logits, self.pooled, self.grads.head_w, K, C, B, 1, True)
        ctx.enqueue_function[_mean_pool_bwd_kernel](
            self.d_pooled.device_buffer, self.d_act.device_buffer, Int32(B), Int32(HW), Int32(C),
            grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
        )

        for rev in range(self.config.n_blocks):
            var l = self.config.n_blocks - 1 - rev
            ctx.enqueue_function[_relu_bwd_kernel](
                self.acts[l].pre_relu2.device_buffer, self.d_act.device_buffer, self.d_tmp.device_buffer,
                Int32(BHW * C), grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
            )
            layernorm_bwd(
                ctx, self.d_tmp, self.acts[l].conv2_out, self.params.blocks[l].ln2_w,
                self.acts[l].ln2_mean, self.acts[l].ln2_rstd, self.d_ln,
                self.grads.blocks[l].ln2_w, self.grads.blocks[l].ln2_b, BHW, C, True,
            )
            add_bias_bwd(ctx, self.d_ln, self.grads.blocks[l].conv2_b, BHW, C)
            matmul_nn(ctx, self.d_ln, self.params.blocks[l].conv2_w, self.d_col, BHW, 9 * C, C)
            matmul_tn(ctx, self.d_ln, self.acts[l].col2, self.grads.blocks[l].conv2_w, C, 9 * C, BHW, 1, True)
            ctx.enqueue_function[_col2im_3x3_kernel](
                self.d_col.device_buffer, self.d_ln.device_buffer, Int32(B), Int32(H), Int32(C),
                grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
            )
            ctx.enqueue_function[_relu_bwd_kernel](
                self.acts[l].ln1_out.device_buffer, self.d_ln.device_buffer, self.d_act.device_buffer,
                Int32(BHW * C), grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
            )
            layernorm_bwd(
                ctx, self.d_act, self.acts[l].conv1_out, self.params.blocks[l].ln1_w,
                self.acts[l].ln1_mean, self.acts[l].ln1_rstd, self.d_ln,
                self.grads.blocks[l].ln1_w, self.grads.blocks[l].ln1_b, BHW, C, True,
            )
            add_bias_bwd(ctx, self.d_ln, self.grads.blocks[l].conv1_b, BHW, C)
            matmul_nn(ctx, self.d_ln, self.params.blocks[l].conv1_w, self.d_col, BHW, 9 * C, C)
            matmul_tn(ctx, self.d_ln, self.acts[l].col1, self.grads.blocks[l].conv1_w, C, 9 * C, BHW, 1, True)
            ctx.enqueue_function[_col2im_3x3_kernel](
                self.d_col.device_buffer, self.d_act.device_buffer, Int32(B), Int32(H), Int32(C),
                grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
            )
            add_inplace(ctx, self.d_act, self.d_tmp)

        ctx.enqueue_function[_relu_bwd_kernel](
            self.stem_pre.device_buffer, self.d_act.device_buffer, self.d_tmp.device_buffer,
            Int32(BHW * C), grid_dim=ceildiv(BHW * C, RN_BLOCK), block_dim=RN_BLOCK,
        )
        add_bias_bwd(ctx, self.d_tmp, self.grads.stem_b, BHW, C)
        matmul_tn(ctx, self.d_tmp, self.stem_col, self.grads.stem_w, C, 9 * self.config.in_chans, BHW, 1, True)
        ctx.synchronize()


def step_resnet_adamw(
    ctx: DeviceContext, mut rn: ResNet, lr: Float32, tc: TrainConfig, step: Int
) raises:
    var b1 = tc.beta1; var b2 = tc.beta2; var wd = tc.weight_decay; var eps = Float32(1e-8)
    adamw_step(ctx, rn.params.stem_w, rn.grads.stem_w, rn.opt_m.stem_w, rn.opt_v.stem_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, rn.params.stem_b, rn.grads.stem_b, rn.opt_m.stem_b, rn.opt_v.stem_b, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, rn.params.head_w, rn.grads.head_w, rn.opt_m.head_w, rn.opt_v.head_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, rn.params.head_b, rn.grads.head_b, rn.opt_m.head_b, rn.opt_v.head_b, lr, b1, b2, eps, 0.0, step)
    for l in range(rn.config.n_blocks):
        adamw_step(ctx, rn.params.blocks[l].conv1_w, rn.grads.blocks[l].conv1_w, rn.opt_m.blocks[l].conv1_w, rn.opt_v.blocks[l].conv1_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, rn.params.blocks[l].conv1_b, rn.grads.blocks[l].conv1_b, rn.opt_m.blocks[l].conv1_b, rn.opt_v.blocks[l].conv1_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, rn.params.blocks[l].ln1_w, rn.grads.blocks[l].ln1_w, rn.opt_m.blocks[l].ln1_w, rn.opt_v.blocks[l].ln1_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, rn.params.blocks[l].ln1_b, rn.grads.blocks[l].ln1_b, rn.opt_m.blocks[l].ln1_b, rn.opt_v.blocks[l].ln1_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, rn.params.blocks[l].conv2_w, rn.grads.blocks[l].conv2_w, rn.opt_m.blocks[l].conv2_w, rn.opt_v.blocks[l].conv2_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, rn.params.blocks[l].conv2_b, rn.grads.blocks[l].conv2_b, rn.opt_m.blocks[l].conv2_b, rn.opt_v.blocks[l].conv2_b, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, rn.params.blocks[l].ln2_w, rn.grads.blocks[l].ln2_w, rn.opt_m.blocks[l].ln2_w, rn.opt_v.blocks[l].ln2_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, rn.params.blocks[l].ln2_b, rn.grads.blocks[l].ln2_b, rn.opt_m.blocks[l].ln2_b, rn.opt_v.blocks[l].ln2_b, lr, b1, b2, eps, 0.0, step)
    ctx.synchronize()
