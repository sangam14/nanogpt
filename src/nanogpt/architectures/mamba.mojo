"""Mamba (Selective State Space Model) Language Model on Apple Silicon Metal GPU.

Architecture (Gu & Dao, 2023 - Mamba: Linear-Time Sequence Modeling with Selective State Spaces):
  - Token embedding (no positional embedding needed; causal 1D conv + SSM encodes position)
  - L x MambaBlock:
      - Pre-LayerNorm
      - Input linear projection: [x, z] = Linear(x_norm)  (each [B, T, D], D = expand * C)
      - Causal 1D depthwise convolution (kernel d_conv) + SiLU -> x_conv
      - Selective parameter projections:
          dt_raw, B, C = Linear(x_conv)
          delta = softplus(Linear(dt_raw))
      - Selective SSM Scan (per channel d, state n):
          A = -exp(A_log)
          h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * x_conv_t
          y_t = sum_n (C_t * h_t) + D_skip * x_conv_t
      - Gated output: y_gated = y * silu(z)
      - Output linear projection + Residual
  - Final LayerNorm -> LM head (weight-tied with token embeddings)
"""

from std.math import ceildiv, exp, log
from std.memory import stack_allocation
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn
from nanogpt.kernels.elementwise import add_into, add_inplace, add_bias_fwd, add_bias_bwd
from nanogpt.kernels.layernorm import layernorm_fwd, layernorm_bwd
from nanogpt.kernels.loss import cross_entropy_fwd_bwd_inplace
from nanogpt.kernels.optimizer import adamw_step
from nanogpt.model import _init_normal_tensor, _init_ones_tensor, _upload_int32


def _mamba_embed_fwd_kernel(
    wte: Pointer[Float32, ImmutAnyOrigin],
    tok_ids: Pointer[Int32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    C: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(BT) * Int(C)
    if idx < total:
        var bt = idx // Int(C)
        var c = idx % Int(C)
        var tok = Int(tok_ids[unsafe_offset=bt])
        dst[unsafe_offset=idx] = wte[unsafe_offset=tok * Int(C) + c]


def _mamba_embed_bwd_kernel(
    d_out: Pointer[Float32, ImmutAnyOrigin],
    tok_ids: Pointer[Int32, ImmutAnyOrigin],
    d_wte: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    C: Int32,
):
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c < Int(C):
        for bt in range(Int(BT)):
            var tok = Int(tok_ids[unsafe_offset=bt])
            d_wte[unsafe_offset=tok * Int(C) + c] = (
                d_wte[unsafe_offset=tok * Int(C) + c] + d_out[unsafe_offset=bt * Int(C) + c]
            )


def _split_xz_fwd_kernel(
    xz: Pointer[Float32, ImmutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    z: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    D: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(BT) * Int(D)
    if idx < total:
        var bt = idx // Int(D)
        var d = idx % Int(D)
        x[unsafe_offset=idx] = xz[unsafe_offset=bt * 2 * Int(D) + d]
        z[unsafe_offset=idx] = xz[unsafe_offset=bt * 2 * Int(D) + Int(D) + d]


def _merge_dxz_bwd_kernel(
    dx: Pointer[Float32, ImmutAnyOrigin],
    dz: Pointer[Float32, ImmutAnyOrigin],
    dxz: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    D: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(BT) * Int(D)
    if idx < total:
        var bt = idx // Int(D)
        var d = idx % Int(D)
        dxz[unsafe_offset=bt * 2 * Int(D) + d] = dx[unsafe_offset=idx]
        dxz[unsafe_offset=bt * 2 * Int(D) + Int(D) + d] = dz[unsafe_offset=idx]


def _causal_conv1d_silu_fwd_kernel(
    x: Pointer[Float32, ImmutAnyOrigin],
    conv_w: Pointer[Float32, ImmutAnyOrigin],
    conv_b: Pointer[Float32, ImmutAnyOrigin],
    conv_pre: Pointer[Float32, MutAnyOrigin],
    x_conv: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    D: Int32,
    d_conv: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(B) * Int(T) * Int(D)
    if idx < total:
        var d = idx % Int(D)
        var bt = idx // Int(D)
        var b = bt // Int(T)
        var t = bt % Int(T)
        var acc = conv_b[unsafe_offset=d]
        var dc = Int(d_conv)
        for k in range(dc):
            var t_in = t - (dc - 1) + k
            if t_in >= 0:
                var x_val = x[unsafe_offset=(b * Int(T) + t_in) * Int(D) + d]
                acc += conv_w[unsafe_offset=d * dc + k] * x_val
        conv_pre[unsafe_offset=idx] = acc
        var sig = Float32(1.0) / (Float32(1.0) + exp(-acc))
        x_conv[unsafe_offset=idx] = acc * sig


def _causal_conv1d_silu_bwd_dx_kernel(
    d_x_conv: Pointer[Float32, ImmutAnyOrigin],
    conv_pre: Pointer[Float32, ImmutAnyOrigin],
    conv_w: Pointer[Float32, ImmutAnyOrigin],
    d_conv_pre: Pointer[Float32, MutAnyOrigin],
    d_x: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    D: Int32,
    d_conv: Int32,
):
    # Pass 1: SiLU backward -> d_conv_pre
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(B) * Int(T) * Int(D)
    if idx < total:
        var pre = conv_pre[unsafe_offset=idx]
        var sig = Float32(1.0) / (Float32(1.0) + exp(-pre))
        var d_silu = sig * (Float32(1.0) + pre * (Float32(1.0) - sig))
        d_conv_pre[unsafe_offset=idx] = d_x_conv[unsafe_offset=idx] * d_silu


def _causal_conv1d_bwd_gather_kernel(
    d_conv_pre: Pointer[Float32, ImmutAnyOrigin],
    x: Pointer[Float32, ImmutAnyOrigin],
    conv_w: Pointer[Float32, ImmutAnyOrigin],
    d_x: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    D: Int32,
    d_conv: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(B) * Int(T) * Int(D)
    if idx < total:
        var d = idx % Int(D)
        var bt = idx // Int(D)
        var b = bt // Int(T)
        var t_in = bt % Int(T)
        var dc = Int(d_conv)
        var acc = Float32(0.0)
        for k in range(dc):
            var t_out = t_in + (dc - 1) - k
            if t_out >= 0 and t_out < Int(T):
                acc += d_conv_pre[unsafe_offset=(b * Int(T) + t_out) * Int(D) + d] * conv_w[unsafe_offset=d * dc + k]
        d_x[unsafe_offset=idx] = acc


def _causal_conv1d_bwd_wb_kernel(
    d_conv_pre: Pointer[Float32, ImmutAnyOrigin],
    x: Pointer[Float32, ImmutAnyOrigin],
    d_conv_w: Pointer[Float32, MutAnyOrigin],
    d_conv_b: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    D: Int32,
    d_conv: Int32,
):
    var d = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if d >= Int(D):
        return
    var dc = Int(d_conv)
    var db = Float32(0.0)
    for b in range(Int(B)):
        for t in range(Int(T)):
            db += d_conv_pre[unsafe_offset=(b * Int(T) + t) * Int(D) + d]
    d_conv_b[unsafe_offset=d] = d_conv_b[unsafe_offset=d] + db

    for k in range(dc):
        var dw = Float32(0.0)
        for b in range(Int(B)):
            for t in range(Int(T)):
                var t_in = t - (dc - 1) + k
                if t_in >= 0:
                    dw += (
                        d_conv_pre[unsafe_offset=(b * Int(T) + t) * Int(D) + d]
                        * x[unsafe_offset=(b * Int(T) + t_in) * Int(D) + d]
                    )
        d_conv_w[unsafe_offset=d * dc + k] = d_conv_w[unsafe_offset=d * dc + k] + dw


def _split_xdbl_fwd_kernel(
    x_dbl: Pointer[Float32, ImmutAnyOrigin],
    dt_raw: Pointer[Float32, MutAnyOrigin],
    B_mat: Pointer[Float32, MutAnyOrigin],
    C_mat: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    dt_rank: Int32,
    N: Int32,
):
    var bt = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if bt >= Int(BT):
        return
    var stride = Int(dt_rank) + 2 * Int(N)
    var base = bt * stride
    for r in range(Int(dt_rank)):
        dt_raw[unsafe_offset=bt * Int(dt_rank) + r] = x_dbl[unsafe_offset=base + r]
    for n in range(Int(N)):
        B_mat[unsafe_offset=bt * Int(N) + n] = x_dbl[unsafe_offset=base + Int(dt_rank) + n]
        C_mat[unsafe_offset=bt * Int(N) + n] = x_dbl[unsafe_offset=base + Int(dt_rank) + Int(N) + n]


def _merge_dxdbl_bwd_kernel(
    d_dt_raw: Pointer[Float32, ImmutAnyOrigin],
    d_B_mat: Pointer[Float32, ImmutAnyOrigin],
    d_C_mat: Pointer[Float32, ImmutAnyOrigin],
    d_x_dbl: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    dt_rank: Int32,
    N: Int32,
):
    var bt = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if bt >= Int(BT):
        return
    var stride = Int(dt_rank) + 2 * Int(N)
    var base = bt * stride
    for r in range(Int(dt_rank)):
        d_x_dbl[unsafe_offset=base + r] = d_dt_raw[unsafe_offset=bt * Int(dt_rank) + r]
    for n in range(Int(N)):
        d_x_dbl[unsafe_offset=base + Int(dt_rank) + n] = d_B_mat[unsafe_offset=bt * Int(N) + n]
        d_x_dbl[unsafe_offset=base + Int(dt_rank) + Int(N) + n] = d_C_mat[unsafe_offset=bt * Int(N) + n]


def _softplus_fwd_kernel(
    dt_pre: Pointer[Float32, ImmutAnyOrigin],
    delta: Pointer[Float32, MutAnyOrigin],
    total: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(total):
        var v = dt_pre[unsafe_offset=idx]
        if v > Float32(20.0):
            delta[unsafe_offset=idx] = v
        else:
            delta[unsafe_offset=idx] = log(Float32(1.0) + exp(v))


def _softplus_bwd_kernel(
    d_delta: Pointer[Float32, ImmutAnyOrigin],
    dt_pre: Pointer[Float32, ImmutAnyOrigin],
    d_dt_pre: Pointer[Float32, MutAnyOrigin],
    total: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(total):
        var v = dt_pre[unsafe_offset=idx]
        var sig = Float32(1.0) / (Float32(1.0) + exp(-v))
        d_dt_pre[unsafe_offset=idx] = d_delta[unsafe_offset=idx] * sig


def _mamba_ssm_fwd_kernel(
    x_conv: Pointer[Float32, ImmutAnyOrigin],
    delta: Pointer[Float32, ImmutAnyOrigin],
    A_log: Pointer[Float32, ImmutAnyOrigin],
    B_mat: Pointer[Float32, ImmutAnyOrigin],
    C_mat: Pointer[Float32, ImmutAnyOrigin],
    D_skip: Pointer[Float32, ImmutAnyOrigin],
    h_hist: Pointer[Float32, MutAnyOrigin],
    y_ssm: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    D: Int32,
    N: Int32,
):
    var bd = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if bd >= Int(B) * Int(D):
        return
    var b = bd // Int(D)
    var d = bd % Int(D)
    var n_i = Int(N)

    var h = stack_allocation[64, Float32]()
    var A_neg = stack_allocation[64, Float32]()
    for n in range(n_i):
        h[unsafe_offset=n] = Float32(0.0)
        A_neg[unsafe_offset=n] = -exp(A_log[unsafe_offset=d * n_i + n])

    var d_val = D_skip[unsafe_offset=d]
    for t in range(Int(T)):
        var bt = b * Int(T) + t
        var x_val = x_conv[unsafe_offset=bt * Int(D) + d]
        var dt = delta[unsafe_offset=bt * Int(D) + d]
        var y_acc = d_val * x_val
        var h_base = (bt * Int(D) + d) * n_i
        for n in range(n_i):
            var dA = exp(dt * A_neg[unsafe_offset=n])
            var b_val = B_mat[unsafe_offset=bt * n_i + n]
            var c_val = C_mat[unsafe_offset=bt * n_i + n]
            var h_new = dA * h[unsafe_offset=n] + dt * b_val * x_val
            h[unsafe_offset=n] = h_new
            h_hist[unsafe_offset=h_base + n] = h_new
            y_acc += c_val * h_new
        y_ssm[unsafe_offset=bt * Int(D) + d] = y_acc


def _mamba_ssm_bwd_kernel(
    d_y_ssm: Pointer[Float32, ImmutAnyOrigin],
    x_conv: Pointer[Float32, ImmutAnyOrigin],
    delta: Pointer[Float32, ImmutAnyOrigin],
    A_log: Pointer[Float32, ImmutAnyOrigin],
    B_mat: Pointer[Float32, ImmutAnyOrigin],
    C_mat: Pointer[Float32, ImmutAnyOrigin],
    D_skip: Pointer[Float32, ImmutAnyOrigin],
    h_hist: Pointer[Float32, ImmutAnyOrigin],
    d_x_conv: Pointer[Float32, MutAnyOrigin],
    d_delta: Pointer[Float32, MutAnyOrigin],
    d_B_contrib: Pointer[Float32, MutAnyOrigin],
    d_C_contrib: Pointer[Float32, MutAnyOrigin],
    d_A_log_b: Pointer[Float32, MutAnyOrigin],
    d_D_skip_b: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    D: Int32,
    N: Int32,
):
    var bd = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if bd >= Int(B) * Int(D):
        return
    var b = bd // Int(D)
    var d = bd % Int(D)
    var n_i = Int(N)

    var dh = stack_allocation[64, Float32]()
    var A_neg = stack_allocation[64, Float32]()
    var dA_log_acc = stack_allocation[64, Float32]()
    for n in range(n_i):
        dh[unsafe_offset=n] = Float32(0.0)
        A_neg[unsafe_offset=n] = -exp(A_log[unsafe_offset=d * n_i + n])
        dA_log_acc[unsafe_offset=n] = Float32(0.0)

    var d_val = D_skip[unsafe_offset=d]
    var dD_acc = Float32(0.0)

    for t in range(Int(T) - 1, -1, -1):
        var bt = b * Int(T) + t
        var dy = d_y_ssm[unsafe_offset=bt * Int(D) + d]
        var x_val = x_conv[unsafe_offset=bt * Int(D) + d]
        var dt = delta[unsafe_offset=bt * Int(D) + d]
        var h_base = (bt * Int(D) + d) * n_i

        dD_acc += dy * x_val
        var dx_acc = dy * d_val
        var ddt_acc = Float32(0.0)

        for n in range(n_i):
            var h_cur = h_hist[unsafe_offset=h_base + n]
            var h_prev = Float32(0.0)
            if t > 0:
                h_prev = h_hist[unsafe_offset=((b * Int(T) + t - 1) * Int(D) + d) * n_i + n]

            var b_val = B_mat[unsafe_offset=bt * n_i + n]
            var c_val = C_mat[unsafe_offset=bt * n_i + n]
            var a_val = A_neg[unsafe_offset=n]
            var dA = exp(dt * a_val)

            d_C_contrib[unsafe_offset=h_base + n] = dy * h_cur
            var dh_cur = dh[unsafe_offset=n] + dy * c_val

            dx_acc += dh_cur * dt * b_val
            d_B_contrib[unsafe_offset=h_base + n] = dh_cur * dt * x_val
            ddt_acc += dh_cur * (dA * a_val * h_prev + b_val * x_val)
            # dA_neg = dh_cur * dA * dt * h_prev; dA_neg / dA_log = a_val
            dA_log_acc[unsafe_offset=n] = dA_log_acc[unsafe_offset=n] + dh_cur * dA * dt * h_prev * a_val
            dh[unsafe_offset=n] = dh_cur * dA

        d_x_conv[unsafe_offset=bt * Int(D) + d] = d_x_conv[unsafe_offset=bt * Int(D) + d] + dx_acc
        d_delta[unsafe_offset=bt * Int(D) + d] = ddt_acc

    d_D_skip_b[unsafe_offset=bd] = dD_acc
    for n in range(n_i):
        d_A_log_b[unsafe_offset=bd * n_i + n] = dA_log_acc[unsafe_offset=n]


def _mamba_reduce_bc_kernel(
    d_B_contrib: Pointer[Float32, ImmutAnyOrigin],
    d_C_contrib: Pointer[Float32, ImmutAnyOrigin],
    d_B_mat: Pointer[Float32, MutAnyOrigin],
    d_C_mat: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    D: Int32,
    N: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(BT) * Int(N)
    if idx < total:
        var bt = idx // Int(N)
        var n = idx % Int(N)
        var acc_b = Float32(0.0)
        var acc_c = Float32(0.0)
        for d in range(Int(D)):
            var off = (bt * Int(D) + d) * Int(N) + n
            acc_b += d_B_contrib[unsafe_offset=off]
            acc_c += d_C_contrib[unsafe_offset=off]
        d_B_mat[unsafe_offset=idx] = acc_b
        d_C_mat[unsafe_offset=idx] = acc_c


def _mamba_reduce_ad_kernel(
    d_A_log_b: Pointer[Float32, ImmutAnyOrigin],
    d_D_skip_b: Pointer[Float32, ImmutAnyOrigin],
    d_A_log: Pointer[Float32, MutAnyOrigin],
    d_D_skip: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    D: Int32,
    N: Int32,
):
    var dn = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if dn < Int(D) * Int(N):
        var d = dn // Int(N)
        var n = dn % Int(N)
        var acc_a = Float32(0.0)
        for b in range(Int(B)):
            acc_a += d_A_log_b[unsafe_offset=(b * Int(D) + d) * Int(N) + n]
        d_A_log[unsafe_offset=dn] = d_A_log[unsafe_offset=dn] + acc_a
    if dn < Int(D):
        var acc_d = Float32(0.0)
        for b in range(Int(B)):
            acc_d += d_D_skip_b[unsafe_offset=b * Int(D) + dn]
        d_D_skip[unsafe_offset=dn] = d_D_skip[unsafe_offset=dn] + acc_d


def _mamba_gate_fwd_kernel(
    y_ssm: Pointer[Float32, ImmutAnyOrigin],
    z: Pointer[Float32, ImmutAnyOrigin],
    y_gated: Pointer[Float32, MutAnyOrigin],
    total: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(total):
        var zv = z[unsafe_offset=idx]
        var sig = Float32(1.0) / (Float32(1.0) + exp(-zv))
        y_gated[unsafe_offset=idx] = y_ssm[unsafe_offset=idx] * zv * sig


def _mamba_gate_bwd_kernel(
    d_y_gated: Pointer[Float32, ImmutAnyOrigin],
    y_ssm: Pointer[Float32, ImmutAnyOrigin],
    z: Pointer[Float32, ImmutAnyOrigin],
    d_y_ssm: Pointer[Float32, MutAnyOrigin],
    d_z: Pointer[Float32, MutAnyOrigin],
    total: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(total):
        var dy = d_y_gated[unsafe_offset=idx]
        var yv = y_ssm[unsafe_offset=idx]
        var zv = z[unsafe_offset=idx]
        var sig = Float32(1.0) / (Float32(1.0) + exp(-zv))
        var silu_z = zv * sig
        var d_silu_z = sig * (Float32(1.0) + zv * (Float32(1.0) - sig))
        d_y_ssm[unsafe_offset=idx] = dy * silu_z
        d_z[unsafe_offset=idx] = dy * yv * d_silu_z


def _init_a_log_tensor(ctx: DeviceContext, mut t: GpuTensor, N: Int) raises:
    var D = t.numel() // N
    var h = List[Float32](capacity=D * N)
    for _ in range(D):
        for n in range(N):
            h.append(log(Float32(n + 1)))
    var tmp = GpuTensor.from_host(ctx, h, t.d0, t.d1, t.d2, t.d3)
    ctx.enqueue_copy(t.device_buffer, tmp.device_buffer)
    ctx.synchronize()


struct MambaConfig(Copyable, Movable):
    var vocab_size: Int
    var block_size: Int
    var n_layer: Int
    var n_embd: Int
    var d_state: Int
    var d_conv: Int
    var expand: Int
    var dt_rank: Int

    def __init__(
        out self,
        vocab_size: Int = 65,
        block_size: Int = 64,
        n_layer: Int = 2,
        n_embd: Int = 64,
        d_state: Int = 16,
        d_conv: Int = 4,
        expand: Int = 2,
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        var r = n_embd // 16
        self.dt_rank = r if r >= 4 else 4


struct MambaBlock(Movable):
    var ln_g: GpuTensor
    var ln_b: GpuTensor
    var in_proj_w: GpuTensor   # [2*D, C]
    var in_proj_b: GpuTensor   # [2*D]
    var conv_w: GpuTensor      # [D, d_conv]
    var conv_b: GpuTensor      # [D]
    var x_proj_w: GpuTensor    # [dt_rank + 2*N, D]
    var dt_proj_w: GpuTensor   # [D, dt_rank]
    var dt_proj_b: GpuTensor   # [D]
    var A_log: GpuTensor       # [D, N]
    var D_skip: GpuTensor      # [D]
    var out_proj_w: GpuTensor  # [C, D]
    var out_proj_b: GpuTensor  # [C]

    var d_ln_g: GpuTensor; var d_ln_b: GpuTensor
    var d_in_proj_w: GpuTensor; var d_in_proj_b: GpuTensor
    var d_conv_w: GpuTensor; var d_conv_b: GpuTensor
    var d_x_proj_w: GpuTensor
    var d_dt_proj_w: GpuTensor; var d_dt_proj_b: GpuTensor
    var d_A_log: GpuTensor; var d_D_skip: GpuTensor
    var d_out_proj_w: GpuTensor; var d_out_proj_b: GpuTensor

    var m_ln_g: GpuTensor; var v_ln_g: GpuTensor
    var m_ln_b: GpuTensor; var v_ln_b: GpuTensor
    var m_in_proj_w: GpuTensor; var v_in_proj_w: GpuTensor
    var m_in_proj_b: GpuTensor; var v_in_proj_b: GpuTensor
    var m_conv_w: GpuTensor; var v_conv_w: GpuTensor
    var m_conv_b: GpuTensor; var v_conv_b: GpuTensor
    var m_x_proj_w: GpuTensor; var v_x_proj_w: GpuTensor
    var m_dt_proj_w: GpuTensor; var v_dt_proj_w: GpuTensor
    var m_dt_proj_b: GpuTensor; var v_dt_proj_b: GpuTensor
    var m_A_log: GpuTensor; var v_A_log: GpuTensor
    var m_D_skip: GpuTensor; var v_D_skip: GpuTensor
    var m_out_proj_w: GpuTensor; var v_out_proj_w: GpuTensor
    var m_out_proj_b: GpuTensor; var v_out_proj_b: GpuTensor

    # Activations
    var x_in: GpuTensor
    var ln_out: GpuTensor
    var ln_mean: GpuTensor
    var ln_rstd: GpuTensor
    var xz: GpuTensor
    var x: GpuTensor
    var z: GpuTensor
    var conv_pre: GpuTensor
    var x_conv: GpuTensor
    var x_dbl: GpuTensor
    var dt_raw: GpuTensor
    var B_mat: GpuTensor
    var C_mat: GpuTensor
    var dt_pre: GpuTensor
    var delta: GpuTensor
    var h_hist: GpuTensor
    var y_ssm: GpuTensor
    var y_gated: GpuTensor
    var out_proj: GpuTensor
    var out: GpuTensor

    def __init__(out self, ctx: DeviceContext, B: Int, T: Int, C: Int, D: Int, N: Int, d_conv: Int, dt_rank: Int) raises:
        var BT = B * T
        var x_dbl_dim = dt_rank + 2 * N

        self.ln_g = GpuTensor.zeros(ctx, C); self.ln_b = GpuTensor.zeros(ctx, C)
        self.in_proj_w = GpuTensor.zeros(ctx, 2 * D, C); self.in_proj_b = GpuTensor.zeros(ctx, 2 * D)
        self.conv_w = GpuTensor.zeros(ctx, D, d_conv); self.conv_b = GpuTensor.zeros(ctx, D)
        self.x_proj_w = GpuTensor.zeros(ctx, x_dbl_dim, D)
        self.dt_proj_w = GpuTensor.zeros(ctx, D, dt_rank); self.dt_proj_b = GpuTensor.zeros(ctx, D)
        self.A_log = GpuTensor.zeros(ctx, D, N); self.D_skip = GpuTensor.zeros(ctx, D)
        self.out_proj_w = GpuTensor.zeros(ctx, C, D); self.out_proj_b = GpuTensor.zeros(ctx, C)

        self.d_ln_g = GpuTensor.zeros(ctx, C); self.d_ln_b = GpuTensor.zeros(ctx, C)
        self.d_in_proj_w = GpuTensor.zeros(ctx, 2 * D, C); self.d_in_proj_b = GpuTensor.zeros(ctx, 2 * D)
        self.d_conv_w = GpuTensor.zeros(ctx, D, d_conv); self.d_conv_b = GpuTensor.zeros(ctx, D)
        self.d_x_proj_w = GpuTensor.zeros(ctx, x_dbl_dim, D)
        self.d_dt_proj_w = GpuTensor.zeros(ctx, D, dt_rank); self.d_dt_proj_b = GpuTensor.zeros(ctx, D)
        self.d_A_log = GpuTensor.zeros(ctx, D, N); self.d_D_skip = GpuTensor.zeros(ctx, D)
        self.d_out_proj_w = GpuTensor.zeros(ctx, C, D); self.d_out_proj_b = GpuTensor.zeros(ctx, C)

        self.m_ln_g = GpuTensor.zeros(ctx, C); self.v_ln_g = GpuTensor.zeros(ctx, C)
        self.m_ln_b = GpuTensor.zeros(ctx, C); self.v_ln_b = GpuTensor.zeros(ctx, C)
        self.m_in_proj_w = GpuTensor.zeros(ctx, 2 * D, C); self.v_in_proj_w = GpuTensor.zeros(ctx, 2 * D, C)
        self.m_in_proj_b = GpuTensor.zeros(ctx, 2 * D); self.v_in_proj_b = GpuTensor.zeros(ctx, 2 * D)
        self.m_conv_w = GpuTensor.zeros(ctx, D, d_conv); self.v_conv_w = GpuTensor.zeros(ctx, D, d_conv)
        self.m_conv_b = GpuTensor.zeros(ctx, D); self.v_conv_b = GpuTensor.zeros(ctx, D)
        self.m_x_proj_w = GpuTensor.zeros(ctx, x_dbl_dim, D); self.v_x_proj_w = GpuTensor.zeros(ctx, x_dbl_dim, D)
        self.m_dt_proj_w = GpuTensor.zeros(ctx, D, dt_rank); self.v_dt_proj_w = GpuTensor.zeros(ctx, D, dt_rank)
        self.m_dt_proj_b = GpuTensor.zeros(ctx, D); self.v_dt_proj_b = GpuTensor.zeros(ctx, D)
        self.m_A_log = GpuTensor.zeros(ctx, D, N); self.v_A_log = GpuTensor.zeros(ctx, D, N)
        self.m_D_skip = GpuTensor.zeros(ctx, D); self.v_D_skip = GpuTensor.zeros(ctx, D)
        self.m_out_proj_w = GpuTensor.zeros(ctx, C, D); self.v_out_proj_w = GpuTensor.zeros(ctx, C, D)
        self.m_out_proj_b = GpuTensor.zeros(ctx, C); self.v_out_proj_b = GpuTensor.zeros(ctx, C)

        self.x_in = GpuTensor.zeros(ctx, BT, C)
        self.ln_out = GpuTensor.zeros(ctx, BT, C)
        self.ln_mean = GpuTensor.zeros(ctx, BT)
        self.ln_rstd = GpuTensor.zeros(ctx, BT)
        self.xz = GpuTensor.zeros(ctx, BT, 2 * D)
        self.x = GpuTensor.zeros(ctx, BT, D)
        self.z = GpuTensor.zeros(ctx, BT, D)
        self.conv_pre = GpuTensor.zeros(ctx, BT, D)
        self.x_conv = GpuTensor.zeros(ctx, BT, D)
        self.x_dbl = GpuTensor.zeros(ctx, BT, x_dbl_dim)
        self.dt_raw = GpuTensor.zeros(ctx, BT, dt_rank)
        self.B_mat = GpuTensor.zeros(ctx, BT, N)
        self.C_mat = GpuTensor.zeros(ctx, BT, N)
        self.dt_pre = GpuTensor.zeros(ctx, BT, D)
        self.delta = GpuTensor.zeros(ctx, BT, D)
        self.h_hist = GpuTensor.zeros(ctx, BT, D, N)
        self.y_ssm = GpuTensor.zeros(ctx, BT, D)
        self.y_gated = GpuTensor.zeros(ctx, BT, D)
        self.out_proj = GpuTensor.zeros(ctx, BT, C)
        self.out = GpuTensor.zeros(ctx, BT, C)


struct MambaLM(Movable):
    var cfg: MambaConfig
    var batch_size: Int
    var wte: GpuTensor
    var blocks: List[MambaBlock]
    var lnf_g: GpuTensor
    var lnf_b: GpuTensor

    var d_wte: GpuTensor
    var d_lnf_g: GpuTensor
    var d_lnf_b: GpuTensor

    var m_wte: GpuTensor; var v_wte: GpuTensor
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
    var d_y_gated: GpuTensor
    var d_y_ssm: GpuTensor
    var d_z: GpuTensor
    var d_x_conv: GpuTensor
    var d_delta: GpuTensor
    var d_dt_pre: GpuTensor
    var d_dt_raw: GpuTensor
    var d_B_mat: GpuTensor
    var d_C_mat: GpuTensor
    var d_x_dbl: GpuTensor
    var d_B_contrib: GpuTensor
    var d_C_contrib: GpuTensor
    var d_A_log_b: GpuTensor
    var d_D_skip_b: GpuTensor
    var d_conv_pre: GpuTensor
    var d_x: GpuTensor
    var d_xz: GpuTensor

    def __init__(
        out self,
        cfg: MambaConfig,
        batch_size: Int,
        var wte: GpuTensor,
        var blocks: List[MambaBlock],
        var lnf_g: GpuTensor,
        var lnf_b: GpuTensor,
        var d_wte: GpuTensor,
        var d_lnf_g: GpuTensor,
        var d_lnf_b: GpuTensor,
        var m_wte: GpuTensor, var v_wte: GpuTensor,
        var m_lnf_g: GpuTensor, var v_lnf_g: GpuTensor,
        var m_lnf_b: GpuTensor, var v_lnf_b: GpuTensor,
        var tok_buf: DeviceBuffer[DType.int32],
        var tgt_buf: DeviceBuffer[DType.int32],
        var x_embed: GpuTensor,
        var lnf_out: GpuTensor,
        var lnf_mean: GpuTensor,
        var lnf_rstd: GpuTensor,
        var logits: GpuTensor,
        var dx: GpuTensor,
        var d_ln_out: GpuTensor,
        var d_y_gated: GpuTensor,
        var d_y_ssm: GpuTensor,
        var d_z: GpuTensor,
        var d_x_conv: GpuTensor,
        var d_delta: GpuTensor,
        var d_dt_pre: GpuTensor,
        var d_dt_raw: GpuTensor,
        var d_B_mat: GpuTensor,
        var d_C_mat: GpuTensor,
        var d_x_dbl: GpuTensor,
        var d_B_contrib: GpuTensor,
        var d_C_contrib: GpuTensor,
        var d_A_log_b: GpuTensor,
        var d_D_skip_b: GpuTensor,
        var d_conv_pre: GpuTensor,
        var d_x: GpuTensor,
        var d_xz: GpuTensor,
    ):
        self.cfg = cfg.copy()
        self.batch_size = batch_size
        self.wte = wte^
        self.blocks = blocks^
        self.lnf_g = lnf_g^; self.lnf_b = lnf_b^
        self.d_wte = d_wte^; self.d_lnf_g = d_lnf_g^; self.d_lnf_b = d_lnf_b^
        self.m_wte = m_wte^; self.v_wte = v_wte^
        self.m_lnf_g = m_lnf_g^; self.v_lnf_g = v_lnf_g^
        self.m_lnf_b = m_lnf_b^; self.v_lnf_b = v_lnf_b^
        self.tok_buf = tok_buf^; self.tgt_buf = tgt_buf^
        self.x_embed = x_embed^
        self.lnf_out = lnf_out^; self.lnf_mean = lnf_mean^; self.lnf_rstd = lnf_rstd^
        self.logits = logits^
        self.dx = dx^; self.d_ln_out = d_ln_out^
        self.d_y_gated = d_y_gated^; self.d_y_ssm = d_y_ssm^; self.d_z = d_z^
        self.d_x_conv = d_x_conv^; self.d_delta = d_delta^; self.d_dt_pre = d_dt_pre^
        self.d_dt_raw = d_dt_raw^; self.d_B_mat = d_B_mat^; self.d_C_mat = d_C_mat^
        self.d_x_dbl = d_x_dbl^; self.d_B_contrib = d_B_contrib^; self.d_C_contrib = d_C_contrib^
        self.d_A_log_b = d_A_log_b^; self.d_D_skip_b = d_D_skip_b^
        self.d_conv_pre = d_conv_pre^; self.d_x = d_x^; self.d_xz = d_xz^

    @staticmethod
    def create(ctx: DeviceContext, cfg: MambaConfig, batch_size: Int) raises -> MambaLM:
        var B = batch_size
        var T = cfg.block_size
        var C = cfg.n_embd
        var V = cfg.vocab_size
        var D = cfg.expand * C
        var N = cfg.d_state
        var BT = B * T
        var x_dbl_dim = cfg.dt_rank + 2 * N

        var blocks = List[MambaBlock]()
        for _ in range(cfg.n_layer):
            blocks.append(MambaBlock(ctx, B, T, C, D, N, cfg.d_conv, cfg.dt_rank))

        return MambaLM(
            cfg, B,
            GpuTensor.zeros(ctx, V, C),
            blocks^,
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, V, C),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, V, C), GpuTensor.zeros(ctx, V, C),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            GpuTensor.zeros(ctx, C), GpuTensor.zeros(ctx, C),
            ctx.enqueue_create_buffer[DType.int32](BT),
            ctx.enqueue_create_buffer[DType.int32](BT),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C), GpuTensor.zeros(ctx, BT), GpuTensor.zeros(ctx, BT),
            GpuTensor.zeros(ctx, BT, V),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, C),
            GpuTensor.zeros(ctx, BT, D),
            GpuTensor.zeros(ctx, BT, D),
            GpuTensor.zeros(ctx, BT, D),
            GpuTensor.zeros(ctx, BT, D),
            GpuTensor.zeros(ctx, BT, D),
            GpuTensor.zeros(ctx, BT, D),
            GpuTensor.zeros(ctx, BT, cfg.dt_rank),
            GpuTensor.zeros(ctx, BT, N),
            GpuTensor.zeros(ctx, BT, N),
            GpuTensor.zeros(ctx, BT, x_dbl_dim),
            GpuTensor.zeros(ctx, BT, D, N),
            GpuTensor.zeros(ctx, BT, D, N),
            GpuTensor.zeros(ctx, B * D, N),
            GpuTensor.zeros(ctx, B * D),
            GpuTensor.zeros(ctx, BT, D),
            GpuTensor.zeros(ctx, BT, D),
            GpuTensor.zeros(ctx, BT, 2 * D),
        )

    def init_weights(mut self, ctx: DeviceContext, seed: Int = 42) raises:
        var std = Float32(0.02)
        var s = UInt64(seed + 1)
        _init_normal_tensor(ctx, self.wte, std, s)
        _init_ones_tensor(ctx, self.lnf_g)
        self.lnf_b.zero_(ctx)
        for l in range(self.cfg.n_layer):
            var bs = seed + 100 * (l + 1)
            _init_ones_tensor(ctx, self.blocks[l].ln_g)
            self.blocks[l].ln_b.zero_(ctx)
            s = UInt64(bs + 1); _init_normal_tensor(ctx, self.blocks[l].in_proj_w, std, s)
            self.blocks[l].in_proj_b.zero_(ctx)
            s = UInt64(bs + 2); _init_normal_tensor(ctx, self.blocks[l].conv_w, std, s)
            self.blocks[l].conv_b.zero_(ctx)
            s = UInt64(bs + 3); _init_normal_tensor(ctx, self.blocks[l].x_proj_w, std, s)
            s = UInt64(bs + 4); _init_normal_tensor(ctx, self.blocks[l].dt_proj_w, std, s)
            self.blocks[l].dt_proj_b.zero_(ctx)
            _init_a_log_tensor(ctx, self.blocks[l].A_log, self.cfg.d_state)
            _init_ones_tensor(ctx, self.blocks[l].D_skip)
            s = UInt64(bs + 5); _init_normal_tensor(ctx, self.blocks[l].out_proj_w, std, s)
            self.blocks[l].out_proj_b.zero_(ctx)

    def forward_loss(mut self, ctx: DeviceContext, tokens: List[Int32], targets: List[Int32]) raises -> Float32:
        var B = self.batch_size
        var T = self.cfg.block_size
        var C = self.cfg.n_embd
        var V = self.cfg.vocab_size
        var D = self.cfg.expand * C
        var N = self.cfg.d_state
        var BT = B * T
        var x_dbl_dim = self.cfg.dt_rank + 2 * N

        _upload_int32(ctx, tokens, self.tok_buf)
        _upload_int32(ctx, targets, self.tgt_buf)

        ctx.enqueue_function[_mamba_embed_fwd_kernel](
            self.wte.device_buffer, self.tok_buf, self.x_embed.device_buffer,
            Int32(BT), Int32(C),
            grid_dim=ceildiv(BT * C, 256), block_dim=256,
        )

        for l in range(self.cfg.n_layer):
            if l == 0:
                ctx.enqueue_copy(self.blocks[l].x_in.device_buffer, self.x_embed.device_buffer)
            else:
                ctx.enqueue_copy(self.blocks[l].x_in.device_buffer, self.blocks[l - 1].out.device_buffer)

            layernorm_fwd(
                ctx, self.blocks[l].x_in, self.blocks[l].ln_g, self.blocks[l].ln_b,
                self.blocks[l].ln_out, self.blocks[l].ln_mean, self.blocks[l].ln_rstd, BT, C,
            )
            matmul_nt(ctx, self.blocks[l].ln_out, self.blocks[l].in_proj_w, self.blocks[l].xz, BT, 2 * D, C)
            add_bias_fwd(ctx, self.blocks[l].xz, self.blocks[l].in_proj_b, BT, 2 * D)
            ctx.enqueue_function[_split_xz_fwd_kernel](
                self.blocks[l].xz.device_buffer,
                self.blocks[l].x.device_buffer, self.blocks[l].z.device_buffer,
                Int32(BT), Int32(D),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )
            ctx.enqueue_function[_causal_conv1d_silu_fwd_kernel](
                self.blocks[l].x.device_buffer,
                self.blocks[l].conv_w.device_buffer, self.blocks[l].conv_b.device_buffer,
                self.blocks[l].conv_pre.device_buffer, self.blocks[l].x_conv.device_buffer,
                Int32(B), Int32(T), Int32(D), Int32(self.cfg.d_conv),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )
            matmul_nt(ctx, self.blocks[l].x_conv, self.blocks[l].x_proj_w, self.blocks[l].x_dbl, BT, x_dbl_dim, D)
            ctx.enqueue_function[_split_xdbl_fwd_kernel](
                self.blocks[l].x_dbl.device_buffer,
                self.blocks[l].dt_raw.device_buffer,
                self.blocks[l].B_mat.device_buffer,
                self.blocks[l].C_mat.device_buffer,
                Int32(BT), Int32(self.cfg.dt_rank), Int32(N),
                grid_dim=ceildiv(BT, 256), block_dim=256,
            )
            matmul_nt(ctx, self.blocks[l].dt_raw, self.blocks[l].dt_proj_w, self.blocks[l].dt_pre, BT, D, self.cfg.dt_rank)
            add_bias_fwd(ctx, self.blocks[l].dt_pre, self.blocks[l].dt_proj_b, BT, D)
            ctx.enqueue_function[_softplus_fwd_kernel](
                self.blocks[l].dt_pre.device_buffer, self.blocks[l].delta.device_buffer, Int32(BT * D),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )
            ctx.enqueue_function[_mamba_ssm_fwd_kernel](
                self.blocks[l].x_conv.device_buffer,
                self.blocks[l].delta.device_buffer,
                self.blocks[l].A_log.device_buffer,
                self.blocks[l].B_mat.device_buffer,
                self.blocks[l].C_mat.device_buffer,
                self.blocks[l].D_skip.device_buffer,
                self.blocks[l].h_hist.device_buffer,
                self.blocks[l].y_ssm.device_buffer,
                Int32(B), Int32(T), Int32(D), Int32(N),
                grid_dim=ceildiv(B * D, 256), block_dim=256,
            )
            ctx.enqueue_function[_mamba_gate_fwd_kernel](
                self.blocks[l].y_ssm.device_buffer,
                self.blocks[l].z.device_buffer,
                self.blocks[l].y_gated.device_buffer,
                Int32(BT * D),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )
            matmul_nt(ctx, self.blocks[l].y_gated, self.blocks[l].out_proj_w, self.blocks[l].out_proj, BT, C, D)
            add_bias_fwd(ctx, self.blocks[l].out_proj, self.blocks[l].out_proj_b, BT, C)
            add_into(ctx, self.blocks[l].x_in, self.blocks[l].out_proj, self.blocks[l].out)

        layernorm_fwd(
            ctx, self.blocks[self.cfg.n_layer - 1].out, self.lnf_g, self.lnf_b,
            self.lnf_out, self.lnf_mean, self.lnf_rstd, BT, C,
        )
        matmul_nt(ctx, self.lnf_out, self.wte, self.logits, BT, V, C)
        return cross_entropy_fwd_bwd_inplace(ctx, self.logits, self.tgt_buf, B, T, V)

    def zero_grad(mut self, ctx: DeviceContext) raises:
        self.d_wte.zero_(ctx)
        self.d_lnf_g.zero_(ctx)
        self.d_lnf_b.zero_(ctx)
        for l in range(self.cfg.n_layer):
            self.blocks[l].d_ln_g.zero_(ctx)
            self.blocks[l].d_ln_b.zero_(ctx)
            self.blocks[l].d_in_proj_w.zero_(ctx)
            self.blocks[l].d_in_proj_b.zero_(ctx)
            self.blocks[l].d_conv_w.zero_(ctx)
            self.blocks[l].d_conv_b.zero_(ctx)
            self.blocks[l].d_x_proj_w.zero_(ctx)
            self.blocks[l].d_dt_proj_w.zero_(ctx)
            self.blocks[l].d_dt_proj_b.zero_(ctx)
            self.blocks[l].d_A_log.zero_(ctx)
            self.blocks[l].d_D_skip.zero_(ctx)
            self.blocks[l].d_out_proj_w.zero_(ctx)
            self.blocks[l].d_out_proj_b.zero_(ctx)

    def backward(mut self, ctx: DeviceContext, tokens: List[Int32]) raises:
        var B = self.batch_size
        var T = self.cfg.block_size
        var C = self.cfg.n_embd
        var V = self.cfg.vocab_size
        var D = self.cfg.expand * C
        var N = self.cfg.d_state
        var BT = B * T
        var x_dbl_dim = self.cfg.dt_rank + 2 * N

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
            add_bias_bwd(ctx, self.dx, self.blocks[l].d_out_proj_b, BT, C)
            matmul_nn(ctx, self.dx, self.blocks[l].out_proj_w, self.d_y_gated, BT, D, C)
            matmul_tn(ctx, self.dx, self.blocks[l].y_gated, self.blocks[l].d_out_proj_w, C, D, BT)

            ctx.enqueue_function[_mamba_gate_bwd_kernel](
                self.d_y_gated.device_buffer,
                self.blocks[l].y_ssm.device_buffer,
                self.blocks[l].z.device_buffer,
                self.d_y_ssm.device_buffer,
                self.d_z.device_buffer,
                Int32(BT * D),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )

            self.d_x_conv.zero_(ctx)
            ctx.enqueue_function[_mamba_ssm_bwd_kernel](
                self.d_y_ssm.device_buffer,
                self.blocks[l].x_conv.device_buffer,
                self.blocks[l].delta.device_buffer,
                self.blocks[l].A_log.device_buffer,
                self.blocks[l].B_mat.device_buffer,
                self.blocks[l].C_mat.device_buffer,
                self.blocks[l].D_skip.device_buffer,
                self.blocks[l].h_hist.device_buffer,
                self.d_x_conv.device_buffer,
                self.d_delta.device_buffer,
                self.d_B_contrib.device_buffer,
                self.d_C_contrib.device_buffer,
                self.d_A_log_b.device_buffer,
                self.d_D_skip_b.device_buffer,
                Int32(B), Int32(T), Int32(D), Int32(N),
                grid_dim=ceildiv(B * D, 256), block_dim=256,
            )
            ctx.enqueue_function[_mamba_reduce_bc_kernel](
                self.d_B_contrib.device_buffer, self.d_C_contrib.device_buffer,
                self.d_B_mat.device_buffer, self.d_C_mat.device_buffer,
                Int32(BT), Int32(D), Int32(N),
                grid_dim=ceildiv(BT * N, 256), block_dim=256,
            )
            ctx.enqueue_function[_mamba_reduce_ad_kernel](
                self.d_A_log_b.device_buffer, self.d_D_skip_b.device_buffer,
                self.blocks[l].d_A_log.device_buffer, self.blocks[l].d_D_skip.device_buffer,
                Int32(B), Int32(D), Int32(N),
                grid_dim=ceildiv(D * N, 256), block_dim=256,
            )

            ctx.enqueue_function[_softplus_bwd_kernel](
                self.d_delta.device_buffer, self.blocks[l].dt_pre.device_buffer,
                self.d_dt_pre.device_buffer, Int32(BT * D),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )
            add_bias_bwd(ctx, self.d_dt_pre, self.blocks[l].d_dt_proj_b, BT, D)
            matmul_nn(ctx, self.d_dt_pre, self.blocks[l].dt_proj_w, self.d_dt_raw, BT, self.cfg.dt_rank, D)
            matmul_tn(ctx, self.d_dt_pre, self.blocks[l].dt_raw, self.blocks[l].d_dt_proj_w, D, self.cfg.dt_rank, BT)

            ctx.enqueue_function[_merge_dxdbl_bwd_kernel](
                self.d_dt_raw.device_buffer,
                self.d_B_mat.device_buffer,
                self.d_C_mat.device_buffer,
                self.d_x_dbl.device_buffer,
                Int32(BT), Int32(self.cfg.dt_rank), Int32(N),
                grid_dim=ceildiv(BT, 256), block_dim=256,
            )
            # Accumulate x_proj backward into d_x_conv (using d_dt_pre as scratch for D-dim matmul)
            matmul_nn(ctx, self.d_x_dbl, self.blocks[l].x_proj_w, self.d_dt_pre, BT, D, x_dbl_dim)
            matmul_tn(ctx, self.d_x_dbl, self.blocks[l].x_conv, self.blocks[l].d_x_proj_w, x_dbl_dim, D, BT)
            add_inplace(ctx, self.d_x_conv, self.d_dt_pre)

            ctx.enqueue_function[_causal_conv1d_silu_bwd_dx_kernel](
                self.d_x_conv.device_buffer,
                self.blocks[l].conv_pre.device_buffer,
                self.blocks[l].conv_w.device_buffer,
                self.d_conv_pre.device_buffer,
                self.d_x.device_buffer,
                Int32(B), Int32(T), Int32(D), Int32(self.cfg.d_conv),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )
            ctx.enqueue_function[_causal_conv1d_bwd_gather_kernel](
                self.d_conv_pre.device_buffer,
                self.blocks[l].x.device_buffer,
                self.blocks[l].conv_w.device_buffer,
                self.d_x.device_buffer,
                Int32(B), Int32(T), Int32(D), Int32(self.cfg.d_conv),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )
            ctx.enqueue_function[_causal_conv1d_bwd_wb_kernel](
                self.d_conv_pre.device_buffer,
                self.blocks[l].x.device_buffer,
                self.blocks[l].d_conv_w.device_buffer,
                self.blocks[l].d_conv_b.device_buffer,
                Int32(B), Int32(T), Int32(D), Int32(self.cfg.d_conv),
                grid_dim=ceildiv(D, 256), block_dim=256,
            )

            ctx.enqueue_function[_merge_dxz_bwd_kernel](
                self.d_x.device_buffer, self.d_z.device_buffer, self.d_xz.device_buffer,
                Int32(BT), Int32(D),
                grid_dim=ceildiv(BT * D, 256), block_dim=256,
            )
            add_bias_bwd(ctx, self.d_xz, self.blocks[l].d_in_proj_b, BT, 2 * D)
            matmul_nn(ctx, self.d_xz, self.blocks[l].in_proj_w, self.d_ln_out, BT, C, 2 * D)
            matmul_tn(ctx, self.d_xz, self.blocks[l].ln_out, self.blocks[l].d_in_proj_w, 2 * D, C, BT)

            layernorm_bwd(
                ctx, self.d_ln_out, self.blocks[l].x_in,
                self.blocks[l].ln_g, self.blocks[l].ln_mean, self.blocks[l].ln_rstd,
                self.blocks[l].out_proj, self.blocks[l].d_ln_g, self.blocks[l].d_ln_b, BT, C,
            )
            add_inplace(ctx, self.dx, self.blocks[l].out_proj)

        ctx.enqueue_function[_mamba_embed_bwd_kernel](
            self.dx.device_buffer, self.tok_buf, self.d_wte.device_buffer,
            Int32(BT), Int32(C),
            grid_dim=ceildiv(C, 256), block_dim=256,
        )


def step_mamba_adamw(
    ctx: DeviceContext,
    mut m: MambaLM,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    step: Int,
) raises:
    adamw_step(ctx, m.wte, m.d_wte, m.m_wte, m.v_wte, lr, beta1, beta2, eps, weight_decay, step)
    adamw_step(ctx, m.lnf_g, m.d_lnf_g, m.m_lnf_g, m.v_lnf_g, lr, beta1, beta2, eps, Float32(0.0), step)
    adamw_step(ctx, m.lnf_b, m.d_lnf_b, m.m_lnf_b, m.v_lnf_b, lr, beta1, beta2, eps, Float32(0.0), step)
    for l in range(m.cfg.n_layer):
        adamw_step(ctx, m.blocks[l].ln_g, m.blocks[l].d_ln_g, m.blocks[l].m_ln_g, m.blocks[l].v_ln_g, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].ln_b, m.blocks[l].d_ln_b, m.blocks[l].m_ln_b, m.blocks[l].v_ln_b, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].in_proj_w, m.blocks[l].d_in_proj_w, m.blocks[l].m_in_proj_w, m.blocks[l].v_in_proj_w, lr, beta1, beta2, eps, weight_decay, step)
        adamw_step(ctx, m.blocks[l].in_proj_b, m.blocks[l].d_in_proj_b, m.blocks[l].m_in_proj_b, m.blocks[l].v_in_proj_b, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].conv_w, m.blocks[l].d_conv_w, m.blocks[l].m_conv_w, m.blocks[l].v_conv_w, lr, beta1, beta2, eps, weight_decay, step)
        adamw_step(ctx, m.blocks[l].conv_b, m.blocks[l].d_conv_b, m.blocks[l].m_conv_b, m.blocks[l].v_conv_b, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].x_proj_w, m.blocks[l].d_x_proj_w, m.blocks[l].m_x_proj_w, m.blocks[l].v_x_proj_w, lr, beta1, beta2, eps, weight_decay, step)
        adamw_step(ctx, m.blocks[l].dt_proj_w, m.blocks[l].d_dt_proj_w, m.blocks[l].m_dt_proj_w, m.blocks[l].v_dt_proj_w, lr, beta1, beta2, eps, weight_decay, step)
        adamw_step(ctx, m.blocks[l].dt_proj_b, m.blocks[l].d_dt_proj_b, m.blocks[l].m_dt_proj_b, m.blocks[l].v_dt_proj_b, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].A_log, m.blocks[l].d_A_log, m.blocks[l].m_A_log, m.blocks[l].v_A_log, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].D_skip, m.blocks[l].d_D_skip, m.blocks[l].m_D_skip, m.blocks[l].v_D_skip, lr, beta1, beta2, eps, Float32(0.0), step)
        adamw_step(ctx, m.blocks[l].out_proj_w, m.blocks[l].d_out_proj_w, m.blocks[l].m_out_proj_w, m.blocks[l].v_out_proj_w, lr, beta1, beta2, eps, weight_decay, step)
        adamw_step(ctx, m.blocks[l].out_proj_b, m.blocks[l].d_out_proj_b, m.blocks[l].m_out_proj_b, m.blocks[l].v_out_proj_b, lr, beta1, beta2, eps, Float32(0.0), step)
