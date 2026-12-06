"""Elman RNN & LSTM language models on Apple Silicon Metal GPU (BPTT)."""

from std.math import ceildiv, exp, tanh
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.config import TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import _init_normal_tensor, _upload_int32
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn
from nanogpt.kernels.elementwise import add_bias_fwd, add_bias_bwd
from nanogpt.kernels.loss import cross_entropy_fwd_bwd_inplace
from nanogpt.kernels.optimizer import adamw_step

comptime RNN_BLOCK = 256


def _sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + exp(-x))


def _tok_embed_fwd_kernel(
    idx: Pointer[Int32, ImmutAnyOrigin],
    wte: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    C: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var total = Int(B) * Int(T) * Int(C)
    if gid < total:
        var c_i = Int(C)
        var c = gid % c_i
        var bt = gid // c_i
        var tok = Int(idx[unsafe_offset=bt])
        out_ptr[unsafe_offset=gid] = wte[unsafe_offset = tok * c_i + c]


def _tok_embed_bwd_kernel(
    idx: Pointer[Int32, ImmutAnyOrigin],
    dx: Pointer[Float32, ImmutAnyOrigin],
    dwte: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    C: Int32,
):
    var c = Int(block_idx.x * block_dim.x + thread_idx.x)
    var c_i = Int(C)
    if c < c_i:
        for bt in range(Int(BT)):
            var tok = Int(idx[unsafe_offset=bt])
            dwte[unsafe_offset = tok * c_i + c] = (
                dwte[unsafe_offset = tok * c_i + c] + dx[unsafe_offset = bt * c_i + c]
            )


def _gather_t_kernel(
    seq: Pointer[Float32, ImmutAnyOrigin],
    step_buf: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    D: Int32,
    t: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var d_i = Int(D)
    var t_i = Int(T)
    if gid < Int(B) * d_i:
        var d = gid % d_i
        var b = gid // d_i
        step_buf[unsafe_offset=gid] = seq[unsafe_offset = (b * t_i + Int(t)) * d_i + d]


def _scatter_t_kernel(
    step_buf: Pointer[Float32, ImmutAnyOrigin],
    seq: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    D: Int32,
    t: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var d_i = Int(D)
    var t_i = Int(T)
    if gid < Int(B) * d_i:
        var d = gid % d_i
        var b = gid // d_i
        seq[unsafe_offset = (b * t_i + Int(t)) * d_i + d] = step_buf[unsafe_offset=gid]


def _rnn_tanh_fwd_kernel(
    xh: Pointer[Float32, ImmutAnyOrigin],
    hh: Pointer[Float32, ImmutAnyOrigin],
    bias: Pointer[Float32, ImmutAnyOrigin],
    h_out: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    H: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var h_i = Int(H)
    if gid < Int(B) * h_i:
        var h = gid % h_i
        var pre = xh[unsafe_offset=gid] + hh[unsafe_offset=gid] + bias[unsafe_offset=h]
        h_out[unsafe_offset=gid] = tanh(pre)


def _rnn_tanh_bwd_kernel(
    dh: Pointer[Float32, ImmutAnyOrigin],
    dh_next: Pointer[Float32, ImmutAnyOrigin],
    h_val: Pointer[Float32, ImmutAnyOrigin],
    dz: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    if gid < Int(n):
        var hv = h_val[unsafe_offset=gid]
        var grad = dh[unsafe_offset=gid] + dh_next[unsafe_offset=gid]
        dz[unsafe_offset=gid] = grad * (Float32(1.0) - hv * hv)


def _lstm_gates_fwd_kernel(
    xh: Pointer[Float32, ImmutAnyOrigin],
    hh: Pointer[Float32, ImmutAnyOrigin],
    bias: Pointer[Float32, ImmutAnyOrigin],
    c_prev: Pointer[Float32, ImmutAnyOrigin],
    gates_out: Pointer[Float32, MutAnyOrigin],
    c_out: Pointer[Float32, MutAnyOrigin],
    h_out: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    H: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var h_i = Int(H)
    if gid < Int(B) * h_i:
        var h = gid % h_i
        var b = gid // h_i
        var g4 = b * (4 * h_i) + h
        var gi = _sigmoid(xh[unsafe_offset=g4] + hh[unsafe_offset=g4] + bias[unsafe_offset=h])
        var gf = _sigmoid(xh[unsafe_offset = g4 + h_i] + hh[unsafe_offset = g4 + h_i] + bias[unsafe_offset = h + h_i])
        var gg = tanh(xh[unsafe_offset = g4 + 2 * h_i] + hh[unsafe_offset = g4 + 2 * h_i] + bias[unsafe_offset = h + 2 * h_i])
        var go = _sigmoid(xh[unsafe_offset = g4 + 3 * h_i] + hh[unsafe_offset = g4 + 3 * h_i] + bias[unsafe_offset = h + 3 * h_i])

        gates_out[unsafe_offset=g4] = gi
        gates_out[unsafe_offset = g4 + h_i] = gf
        gates_out[unsafe_offset = g4 + 2 * h_i] = gg
        gates_out[unsafe_offset = g4 + 3 * h_i] = go

        var c_val = gf * c_prev[unsafe_offset=gid] + gi * gg
        c_out[unsafe_offset=gid] = c_val
        h_out[unsafe_offset=gid] = go * tanh(c_val)


def _lstm_gates_bwd_kernel(
    dh: Pointer[Float32, ImmutAnyOrigin],
    dh_next: Pointer[Float32, ImmutAnyOrigin],
    dc_next: Pointer[Float32, ImmutAnyOrigin],
    gates: Pointer[Float32, ImmutAnyOrigin],
    c_prev: Pointer[Float32, ImmutAnyOrigin],
    c_cur: Pointer[Float32, ImmutAnyOrigin],
    dgates: Pointer[Float32, MutAnyOrigin],
    dc_prev: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    H: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var h_i = Int(H)
    if gid < Int(B) * h_i:
        var h = gid % h_i
        var b = gid // h_i
        var g4 = b * (4 * h_i) + h
        var gi = gates[unsafe_offset=g4]
        var gf = gates[unsafe_offset = g4 + h_i]
        var gg = gates[unsafe_offset = g4 + 2 * h_i]
        var go = gates[unsafe_offset = g4 + 3 * h_i]

        var tc = tanh(c_cur[unsafe_offset=gid])
        var d_h = dh[unsafe_offset=gid] + dh_next[unsafe_offset=gid]
        var d_o = d_h * tc * go * (Float32(1.0) - go)
        var d_c = d_h * go * (Float32(1.0) - tc * tc) + dc_next[unsafe_offset=gid]

        var d_i = d_c * gg * gi * (Float32(1.0) - gi)
        var d_f = d_c * c_prev[unsafe_offset=gid] * gf * (Float32(1.0) - gf)
        var d_g = d_c * gi * (Float32(1.0) - gg * gg)

        dgates[unsafe_offset=g4] = d_i
        dgates[unsafe_offset = g4 + h_i] = d_f
        dgates[unsafe_offset = g4 + 2 * h_i] = d_g
        dgates[unsafe_offset = g4 + 3 * h_i] = d_o
        dc_prev[unsafe_offset=gid] = d_c * gf


struct RNNConfig(Copyable, Movable):
    var vocab_size: Int
    var n_embd: Int
    var hidden_size: Int

    def __init__(out self, vocab_size: Int = 65, n_embd: Int = 64, hidden_size: Int = 128):
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.hidden_size = hidden_size


struct RNNTensors(Movable):
    var wte: GpuTensor
    var w_xh: GpuTensor
    var w_hh: GpuTensor
    var b_h: GpuTensor
    var head_w: GpuTensor
    var head_b: GpuTensor

    def __init__(
        out self,
        var wte: GpuTensor, var w_xh: GpuTensor, var w_hh: GpuTensor,
        var b_h: GpuTensor, var head_w: GpuTensor, var head_b: GpuTensor,
    ):
        self.wte = wte^; self.w_xh = w_xh^; self.w_hh = w_hh^
        self.b_h = b_h^; self.head_w = head_w^; self.head_b = head_b^

    @staticmethod
    def zeros(ctx: DeviceContext, cfg: RNNConfig, mult: Int = 1) raises -> RNNTensors:
        var H = cfg.hidden_size
        return RNNTensors(
            GpuTensor.zeros(ctx, cfg.vocab_size, cfg.n_embd),
            GpuTensor.zeros(ctx, mult * H, cfg.n_embd),
            GpuTensor.zeros(ctx, mult * H, H),
            GpuTensor.zeros(ctx, mult * H),
            GpuTensor.zeros(ctx, cfg.vocab_size, H),
            GpuTensor.zeros(ctx, cfg.vocab_size),
        )


struct RNNLM(Movable):
    """Elman tanh RNN language model with BPTT on Metal GPU."""

    var config: RNNConfig
    var batch_size: Int
    var seq_len: Int
    var params: RNNTensors
    var grads: RNNTensors
    var opt_m: RNNTensors
    var opt_v: RNNTensors
    var idx_gpu: DeviceBuffer[DType.int32]
    var targets_gpu: DeviceBuffer[DType.int32]
    var x_emb: GpuTensor
    var h_seq: GpuTensor
    var h_step: GpuTensor
    var x_step: GpuTensor
    var xh_buf: GpuTensor
    var hh_buf: GpuTensor
    var logits: GpuTensor
    var dh_seq: GpuTensor
    var dh_step: GpuTensor
    var dh_next: GpuTensor
    var dz_step: GpuTensor
    var dx_step: GpuTensor
    var dx_seq: GpuTensor

    def __init__(
        out self, config: RNNConfig, batch_size: Int, seq_len: Int,
        var params: RNNTensors, var grads: RNNTensors,
        var opt_m: RNNTensors, var opt_v: RNNTensors,
        var idx_gpu: DeviceBuffer[DType.int32], var targets_gpu: DeviceBuffer[DType.int32],
        var x_emb: GpuTensor, var h_seq: GpuTensor, var h_step: GpuTensor,
        var x_step: GpuTensor, var xh_buf: GpuTensor, var hh_buf: GpuTensor,
        var logits: GpuTensor, var dh_seq: GpuTensor, var dh_step: GpuTensor,
        var dh_next: GpuTensor, var dz_step: GpuTensor, var dx_step: GpuTensor, var dx_seq: GpuTensor,
    ):
        self.config = config.copy(); self.batch_size = batch_size; self.seq_len = seq_len
        self.params = params^; self.grads = grads^; self.opt_m = opt_m^; self.opt_v = opt_v^
        self.idx_gpu = idx_gpu^; self.targets_gpu = targets_gpu^
        self.x_emb = x_emb^; self.h_seq = h_seq^; self.h_step = h_step^
        self.x_step = x_step^; self.xh_buf = xh_buf^; self.hh_buf = hh_buf^
        self.logits = logits^; self.dh_seq = dh_seq^; self.dh_step = dh_step^
        self.dh_next = dh_next^; self.dz_step = dz_step^; self.dx_step = dx_step^; self.dx_seq = dx_seq^

    @staticmethod
    def create(ctx: DeviceContext, config: RNNConfig, batch_size: Int, seq_len: Int) raises -> RNNLM:
        var B = batch_size; var T = seq_len; var BT = B * T
        var C = config.n_embd; var H = config.hidden_size; var V = config.vocab_size
        return RNNLM(
            config, batch_size, seq_len,
            RNNTensors.zeros(ctx, config, 1), RNNTensors.zeros(ctx, config, 1),
            RNNTensors.zeros(ctx, config, 1), RNNTensors.zeros(ctx, config, 1),
            ctx.enqueue_create_buffer[DType.int32](BT),
            ctx.enqueue_create_buffer[DType.int32](BT),
            GpuTensor.zeros(ctx, BT, C), GpuTensor.zeros(ctx, BT, H), GpuTensor.zeros(ctx, B, H),
            GpuTensor.zeros(ctx, B, C), GpuTensor.zeros(ctx, B, H), GpuTensor.zeros(ctx, B, H),
            GpuTensor.zeros(ctx, BT, V), GpuTensor.zeros(ctx, BT, H), GpuTensor.zeros(ctx, B, H),
            GpuTensor.zeros(ctx, B, H), GpuTensor.zeros(ctx, B, H), GpuTensor.zeros(ctx, B, C),
            GpuTensor.zeros(ctx, BT, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: UInt64) raises:
        var s = seed; var std = Float32(0.05)
        _init_normal_tensor(ctx, self.params.wte, std, s)
        _init_normal_tensor(ctx, self.params.w_xh, std, s)
        _init_normal_tensor(ctx, self.params.w_hh, std, s)
        self.params.b_h.zero_(ctx)
        _init_normal_tensor(ctx, self.params.head_w, std, s)
        self.params.head_b.zero_(ctx)

    def zero_grad(mut self, ctx: DeviceContext) raises:
        self.grads.wte.zero_(ctx); self.grads.w_xh.zero_(ctx); self.grads.w_hh.zero_(ctx)
        self.grads.b_h.zero_(ctx); self.grads.head_w.zero_(ctx); self.grads.head_b.zero_(ctx)

    def forward(mut self, ctx: DeviceContext, idx: List[Int32], targets: List[Int32]) raises -> Float32:
        var B = self.batch_size; var T = self.seq_len; var BT = B * T
        var C = self.config.n_embd; var H = self.config.hidden_size; var V = self.config.vocab_size
        _upload_int32(ctx, idx, self.idx_gpu)
        _upload_int32(ctx, targets, self.targets_gpu)

        ctx.enqueue_function[_tok_embed_fwd_kernel](
            self.idx_gpu, self.params.wte.device_buffer, self.x_emb.device_buffer,
            Int32(B), Int32(T), Int32(C), grid_dim=ceildiv(BT * C, RNN_BLOCK), block_dim=RNN_BLOCK,
        )
        self.h_step.zero_(ctx)
        for t in range(T):
            ctx.enqueue_function[_gather_t_kernel](
                self.x_emb.device_buffer, self.x_step.device_buffer, Int32(B), Int32(T), Int32(C), Int32(t),
                grid_dim=ceildiv(B * C, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            matmul_nt(ctx, self.x_step, self.params.w_xh, self.xh_buf, B, H, C)
            matmul_nt(ctx, self.h_step, self.params.w_hh, self.hh_buf, B, H, H)
            ctx.enqueue_function[_rnn_tanh_fwd_kernel](
                self.xh_buf.device_buffer, self.hh_buf.device_buffer, self.params.b_h.device_buffer,
                self.h_step.device_buffer, Int32(B), Int32(H),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_function[_scatter_t_kernel](
                self.h_step.device_buffer, self.h_seq.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
        matmul_nt(ctx, self.h_seq, self.params.head_w, self.logits, BT, V, H)
        add_bias_fwd(ctx, self.logits, self.params.head_b, BT, V)
        return cross_entropy_fwd_bwd_inplace(ctx, self.logits, self.targets_gpu, B, T, V)

    def backward(mut self, ctx: DeviceContext) raises:
        var B = self.batch_size; var T = self.seq_len; var BT = B * T
        var C = self.config.n_embd; var H = self.config.hidden_size; var V = self.config.vocab_size
        add_bias_bwd(ctx, self.logits, self.grads.head_b, BT, V)
        matmul_nn(ctx, self.logits, self.params.head_w, self.dh_seq, BT, H, V)
        matmul_tn(ctx, self.logits, self.h_seq, self.grads.head_w, V, H, BT, 1, True)

        self.dh_next.zero_(ctx)
        for rev in range(T):
            var t = T - 1 - rev
            ctx.enqueue_function[_gather_t_kernel](
                self.dh_seq.device_buffer, self.dh_step.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_function[_gather_t_kernel](
                self.h_seq.device_buffer, self.h_step.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_function[_rnn_tanh_bwd_kernel](
                self.dh_step.device_buffer, self.dh_next.device_buffer, self.h_step.device_buffer,
                self.dz_step.device_buffer, Int32(B * H),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            add_bias_bwd(ctx, self.dz_step, self.grads.b_h, B, H)
            ctx.enqueue_function[_gather_t_kernel](
                self.x_emb.device_buffer, self.x_step.device_buffer, Int32(B), Int32(T), Int32(C), Int32(t),
                grid_dim=ceildiv(B * C, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            matmul_tn(ctx, self.dz_step, self.x_step, self.grads.w_xh, H, C, B, 1, True)
            if t > 0:
                ctx.enqueue_function[_gather_t_kernel](
                    self.h_seq.device_buffer, self.h_step.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t - 1),
                    grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
                )
            else:
                self.h_step.zero_(ctx)
            matmul_tn(ctx, self.dz_step, self.h_step, self.grads.w_hh, H, H, B, 1, True)
            matmul_nn(ctx, self.dz_step, self.params.w_xh, self.dx_step, B, C, H)
            ctx.enqueue_function[_scatter_t_kernel](
                self.dx_step.device_buffer, self.dx_seq.device_buffer, Int32(B), Int32(T), Int32(C), Int32(t),
                grid_dim=ceildiv(B * C, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            matmul_nn(ctx, self.dz_step, self.params.w_hh, self.dh_next, B, H, H)

        ctx.enqueue_function[_tok_embed_bwd_kernel](
            self.idx_gpu, self.dx_seq.device_buffer, self.grads.wte.device_buffer, Int32(BT), Int32(C),
            grid_dim=ceildiv(C, RNN_BLOCK), block_dim=RNN_BLOCK,
        )
        ctx.synchronize()


struct LSTMLM(Movable):
    """4-gate LSTM language model with BPTT on Metal GPU."""

    var config: RNNConfig
    var batch_size: Int
    var seq_len: Int
    var params: RNNTensors
    var grads: RNNTensors
    var opt_m: RNNTensors
    var opt_v: RNNTensors
    var idx_gpu: DeviceBuffer[DType.int32]
    var targets_gpu: DeviceBuffer[DType.int32]
    var x_emb: GpuTensor
    var h_seq: GpuTensor
    var c_seq: GpuTensor
    var gates_seq: GpuTensor
    var h_step: GpuTensor
    var c_prev: GpuTensor
    var c_cur: GpuTensor
    var gates_step: GpuTensor
    var x_step: GpuTensor
    var xh_buf: GpuTensor
    var hh_buf: GpuTensor
    var logits: GpuTensor
    var dh_seq: GpuTensor
    var dh_step: GpuTensor
    var dh_next: GpuTensor
    var dc_next: GpuTensor
    var dc_prev: GpuTensor
    var dgates_step: GpuTensor
    var dx_step: GpuTensor
    var dx_seq: GpuTensor

    def __init__(
        out self, config: RNNConfig, batch_size: Int, seq_len: Int,
        var params: RNNTensors, var grads: RNNTensors,
        var opt_m: RNNTensors, var opt_v: RNNTensors,
        var idx_gpu: DeviceBuffer[DType.int32], var targets_gpu: DeviceBuffer[DType.int32],
        var x_emb: GpuTensor, var h_seq: GpuTensor, var c_seq: GpuTensor, var gates_seq: GpuTensor,
        var h_step: GpuTensor, var c_prev: GpuTensor, var c_cur: GpuTensor, var gates_step: GpuTensor,
        var x_step: GpuTensor, var xh_buf: GpuTensor, var hh_buf: GpuTensor,
        var logits: GpuTensor, var dh_seq: GpuTensor, var dh_step: GpuTensor,
        var dh_next: GpuTensor, var dc_next: GpuTensor, var dc_prev: GpuTensor,
        var dgates_step: GpuTensor, var dx_step: GpuTensor, var dx_seq: GpuTensor,
    ):
        self.config = config.copy(); self.batch_size = batch_size; self.seq_len = seq_len
        self.params = params^; self.grads = grads^; self.opt_m = opt_m^; self.opt_v = opt_v^
        self.idx_gpu = idx_gpu^; self.targets_gpu = targets_gpu^
        self.x_emb = x_emb^; self.h_seq = h_seq^; self.c_seq = c_seq^; self.gates_seq = gates_seq^
        self.h_step = h_step^; self.c_prev = c_prev^; self.c_cur = c_cur^; self.gates_step = gates_step^
        self.x_step = x_step^; self.xh_buf = xh_buf^; self.hh_buf = hh_buf^
        self.logits = logits^; self.dh_seq = dh_seq^; self.dh_step = dh_step^
        self.dh_next = dh_next^; self.dc_next = dc_next^; self.dc_prev = dc_prev^
        self.dgates_step = dgates_step^; self.dx_step = dx_step^; self.dx_seq = dx_seq^

    @staticmethod
    def create(ctx: DeviceContext, config: RNNConfig, batch_size: Int, seq_len: Int) raises -> LSTMLM:
        var B = batch_size; var T = seq_len; var BT = B * T
        var C = config.n_embd; var H = config.hidden_size; var V = config.vocab_size
        return LSTMLM(
            config, batch_size, seq_len,
            RNNTensors.zeros(ctx, config, 4), RNNTensors.zeros(ctx, config, 4),
            RNNTensors.zeros(ctx, config, 4), RNNTensors.zeros(ctx, config, 4),
            ctx.enqueue_create_buffer[DType.int32](BT),
            ctx.enqueue_create_buffer[DType.int32](BT),
            GpuTensor.zeros(ctx, BT, C), GpuTensor.zeros(ctx, BT, H),
            GpuTensor.zeros(ctx, BT, H), GpuTensor.zeros(ctx, BT, 4 * H),
            GpuTensor.zeros(ctx, B, H), GpuTensor.zeros(ctx, B, H),
            GpuTensor.zeros(ctx, B, H), GpuTensor.zeros(ctx, B, 4 * H),
            GpuTensor.zeros(ctx, B, C), GpuTensor.zeros(ctx, B, 4 * H), GpuTensor.zeros(ctx, B, 4 * H),
            GpuTensor.zeros(ctx, BT, V), GpuTensor.zeros(ctx, BT, H), GpuTensor.zeros(ctx, B, H),
            GpuTensor.zeros(ctx, B, H), GpuTensor.zeros(ctx, B, H), GpuTensor.zeros(ctx, B, H),
            GpuTensor.zeros(ctx, B, 4 * H), GpuTensor.zeros(ctx, B, C), GpuTensor.zeros(ctx, BT, C),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: UInt64) raises:
        var s = seed; var std = Float32(0.05)
        _init_normal_tensor(ctx, self.params.wte, std, s)
        _init_normal_tensor(ctx, self.params.w_xh, std, s)
        _init_normal_tensor(ctx, self.params.w_hh, std, s)
        self.params.b_h.zero_(ctx)
        _init_normal_tensor(ctx, self.params.head_w, std, s)
        self.params.head_b.zero_(ctx)

    def zero_grad(mut self, ctx: DeviceContext) raises:
        self.grads.wte.zero_(ctx); self.grads.w_xh.zero_(ctx); self.grads.w_hh.zero_(ctx)
        self.grads.b_h.zero_(ctx); self.grads.head_w.zero_(ctx); self.grads.head_b.zero_(ctx)

    def forward(mut self, ctx: DeviceContext, idx: List[Int32], targets: List[Int32]) raises -> Float32:
        var B = self.batch_size; var T = self.seq_len; var BT = B * T
        var C = self.config.n_embd; var H = self.config.hidden_size; var V = self.config.vocab_size
        _upload_int32(ctx, idx, self.idx_gpu)
        _upload_int32(ctx, targets, self.targets_gpu)

        ctx.enqueue_function[_tok_embed_fwd_kernel](
            self.idx_gpu, self.params.wte.device_buffer, self.x_emb.device_buffer,
            Int32(B), Int32(T), Int32(C), grid_dim=ceildiv(BT * C, RNN_BLOCK), block_dim=RNN_BLOCK,
        )
        self.h_step.zero_(ctx)
        self.c_prev.zero_(ctx)
        for t in range(T):
            ctx.enqueue_function[_gather_t_kernel](
                self.x_emb.device_buffer, self.x_step.device_buffer, Int32(B), Int32(T), Int32(C), Int32(t),
                grid_dim=ceildiv(B * C, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            matmul_nt(ctx, self.x_step, self.params.w_xh, self.xh_buf, B, 4 * H, C)
            matmul_nt(ctx, self.h_step, self.params.w_hh, self.hh_buf, B, 4 * H, H)
            ctx.enqueue_function[_lstm_gates_fwd_kernel](
                self.xh_buf.device_buffer, self.hh_buf.device_buffer, self.params.b_h.device_buffer,
                self.c_prev.device_buffer, self.gates_step.device_buffer,
                self.c_cur.device_buffer, self.h_step.device_buffer,
                Int32(B), Int32(H), grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_copy(self.c_prev.device_buffer, self.c_cur.device_buffer)
            ctx.enqueue_function[_scatter_t_kernel](
                self.h_step.device_buffer, self.h_seq.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_function[_scatter_t_kernel](
                self.c_cur.device_buffer, self.c_seq.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_function[_scatter_t_kernel](
                self.gates_step.device_buffer, self.gates_seq.device_buffer, Int32(B), Int32(T), Int32(4 * H), Int32(t),
                grid_dim=ceildiv(B * 4 * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
        matmul_nt(ctx, self.h_seq, self.params.head_w, self.logits, BT, V, H)
        add_bias_fwd(ctx, self.logits, self.params.head_b, BT, V)
        return cross_entropy_fwd_bwd_inplace(ctx, self.logits, self.targets_gpu, B, T, V)

    def backward(mut self, ctx: DeviceContext) raises:
        var B = self.batch_size; var T = self.seq_len; var BT = B * T
        var C = self.config.n_embd; var H = self.config.hidden_size; var V = self.config.vocab_size
        add_bias_bwd(ctx, self.logits, self.grads.head_b, BT, V)
        matmul_nn(ctx, self.logits, self.params.head_w, self.dh_seq, BT, H, V)
        matmul_tn(ctx, self.logits, self.h_seq, self.grads.head_w, V, H, BT, 1, True)

        self.dh_next.zero_(ctx)
        self.dc_next.zero_(ctx)
        for rev in range(T):
            var t = T - 1 - rev
            ctx.enqueue_function[_gather_t_kernel](
                self.dh_seq.device_buffer, self.dh_step.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_function[_gather_t_kernel](
                self.gates_seq.device_buffer, self.gates_step.device_buffer, Int32(B), Int32(T), Int32(4 * H), Int32(t),
                grid_dim=ceildiv(B * 4 * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_function[_gather_t_kernel](
                self.c_seq.device_buffer, self.c_cur.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t),
                grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            if t > 0:
                ctx.enqueue_function[_gather_t_kernel](
                    self.c_seq.device_buffer, self.c_prev.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t - 1),
                    grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
                )
            else:
                self.c_prev.zero_(ctx)

            ctx.enqueue_function[_lstm_gates_bwd_kernel](
                self.dh_step.device_buffer, self.dh_next.device_buffer, self.dc_next.device_buffer,
                self.gates_step.device_buffer, self.c_prev.device_buffer, self.c_cur.device_buffer,
                self.dgates_step.device_buffer, self.dc_prev.device_buffer,
                Int32(B), Int32(H), grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            ctx.enqueue_copy(self.dc_next.device_buffer, self.dc_prev.device_buffer)
            add_bias_bwd(ctx, self.dgates_step, self.grads.b_h, B, 4 * H)

            ctx.enqueue_function[_gather_t_kernel](
                self.x_emb.device_buffer, self.x_step.device_buffer, Int32(B), Int32(T), Int32(C), Int32(t),
                grid_dim=ceildiv(B * C, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            matmul_tn(ctx, self.dgates_step, self.x_step, self.grads.w_xh, 4 * H, C, B, 1, True)
            if t > 0:
                ctx.enqueue_function[_gather_t_kernel](
                    self.h_seq.device_buffer, self.h_step.device_buffer, Int32(B), Int32(T), Int32(H), Int32(t - 1),
                    grid_dim=ceildiv(B * H, RNN_BLOCK), block_dim=RNN_BLOCK,
                )
            else:
                self.h_step.zero_(ctx)
            matmul_tn(ctx, self.dgates_step, self.h_step, self.grads.w_hh, 4 * H, H, B, 1, True)
            matmul_nn(ctx, self.dgates_step, self.params.w_xh, self.dx_step, B, C, 4 * H)
            ctx.enqueue_function[_scatter_t_kernel](
                self.dx_step.device_buffer, self.dx_seq.device_buffer, Int32(B), Int32(T), Int32(C), Int32(t),
                grid_dim=ceildiv(B * C, RNN_BLOCK), block_dim=RNN_BLOCK,
            )
            matmul_nn(ctx, self.dgates_step, self.params.w_hh, self.dh_next, B, H, 4 * H)

        ctx.enqueue_function[_tok_embed_bwd_kernel](
            self.idx_gpu, self.dx_seq.device_buffer, self.grads.wte.device_buffer, Int32(BT), Int32(C),
            grid_dim=ceildiv(C, RNN_BLOCK), block_dim=RNN_BLOCK,
        )
        ctx.synchronize()


def _step_rnn_tensors(
    ctx: DeviceContext, mut p: RNNTensors, g: RNNTensors, mut m: RNNTensors, mut v: RNNTensors,
    lr: Float32, tc: TrainConfig, step: Int,
) raises:
    var b1 = tc.beta1; var b2 = tc.beta2; var wd = tc.weight_decay; var eps = Float32(1e-8)
    adamw_step(ctx, p.wte, g.wte, m.wte, v.wte, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, p.w_xh, g.w_xh, m.w_xh, v.w_xh, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, p.w_hh, g.w_hh, m.w_hh, v.w_hh, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, p.b_h, g.b_h, m.b_h, v.b_h, lr, b1, b2, eps, 0.0, step)
    adamw_step(ctx, p.head_w, g.head_w, m.head_w, v.head_w, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, p.head_b, g.head_b, m.head_b, v.head_b, lr, b1, b2, eps, 0.0, step)
    ctx.synchronize()


def step_rnn_adamw(ctx: DeviceContext, mut r: RNNLM, lr: Float32, tc: TrainConfig, step: Int) raises:
    _step_rnn_tensors(ctx, r.params, r.grads, r.opt_m, r.opt_v, lr, tc, step)


def step_lstm_adamw(ctx: DeviceContext, mut l: LSTMLM, lr: Float32, tc: TrainConfig, step: Int) raises:
    _step_rnn_tensors(ctx, l.params, l.grads, l.opt_m, l.opt_v, lr, tc, step)
