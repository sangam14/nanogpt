"""Token + positional embedding forward and backward Metal GPU kernels.

Forward:
  out[b, t, c] = wte[idx[b, t], c] + wpe[t, c]

Backward:
  dwte[idx[b, t], c] += dout[b, t, c]
  dwpe[t, c]         += dout[b, t, c]

To guarantee race-free accumulation into `dwte` when multiple (b, t) positions
share the same token ID, `embedding_bwd` assigns one GPU thread per embedding
channel `c` and iterates over `bt in 0..(B * T)`.
"""

from std.math import ceildiv
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.tensor import GpuTensor

comptime EMB_BLOCK = 256


def _embedding_fwd_kernel(
    idx: Pointer[Int32, ImmutAnyOrigin],
    wte: Pointer[Float32, ImmutAnyOrigin],
    wpe: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    B: Int32,
    T: Int32,
    C: Int32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var b_i = Int(B)
    var t_i = Int(T)
    var c_i = Int(C)
    var total = b_i * t_i * c_i
    if gid < total:
        var c = gid % c_i
        var bt = gid // c_i
        var t = bt % t_i
        var tok = Int(idx[unsafe_offset=bt])
        out_ptr[unsafe_offset=gid] = (
            wte[unsafe_offset = tok * c_i + c] + wpe[unsafe_offset = t * c_i + c]
        )


def _embedding_bwd_kernel(
    idx: Pointer[Int32, ImmutAnyOrigin],
    dout: Pointer[Float32, ImmutAnyOrigin],
    dwte: Pointer[Float32, MutAnyOrigin],
    dwpe: Pointer[Float32, MutAnyOrigin],
    BT: Int32,
    T: Int32,
    C: Int32,
):
    var c = Int(block_idx.x * block_dim.x + thread_idx.x)
    var c_i = Int(C)
    var bt_i = Int(BT)
    var t_i = Int(T)
    if c < c_i:
        for bt in range(bt_i):
            var tok = Int(idx[unsafe_offset=bt])
            var t = bt % t_i
            var g = dout[unsafe_offset = bt * c_i + c]
            dwte[unsafe_offset = tok * c_i + c] = (
                dwte[unsafe_offset = tok * c_i + c] + g
            )
            dwpe[unsafe_offset = t * c_i + c] = (
                dwpe[unsafe_offset = t * c_i + c] + g
            )


def embedding_fwd(
    ctx: DeviceContext,
    idx_gpu: DeviceBuffer[DType.int32],
    wte: GpuTensor,
    wpe: GpuTensor,
    mut out: GpuTensor,
    B: Int,
    T: Int,
    C: Int,
) raises:
    """Compute token + positional embeddings `out[B, T, C]` on Metal GPU."""
    var total = B * T * C
    ctx.enqueue_function[_embedding_fwd_kernel](
        idx_gpu,
        wte.device_buffer,
        wpe.device_buffer,
        out.device_buffer,
        Int32(B),
        Int32(T),
        Int32(C),
        grid_dim=ceildiv(total, EMB_BLOCK),
        block_dim=EMB_BLOCK,
    )


def embedding_bwd(
    ctx: DeviceContext,
    idx_gpu: DeviceBuffer[DType.int32],
    dout: GpuTensor,
    mut dwte: GpuTensor,
    mut dwpe: GpuTensor,
    B: Int,
    T: Int,
    C: Int,
) raises:
    """Accumulate embedding gradients into `dwte` and `dwpe` race-free."""
    ctx.enqueue_function[_embedding_bwd_kernel](
        idx_gpu,
        dout.device_buffer,
        dwte.device_buffer,
        dwpe.device_buffer,
        Int32(B * T),
        Int32(T),
        Int32(C),
        grid_dim=ceildiv(C, EMB_BLOCK),
        block_dim=EMB_BLOCK,
    )
