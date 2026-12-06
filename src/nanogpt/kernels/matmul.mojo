"""Register-blocked tiled Apple Silicon Metal GPU matrix multiplication kernels (NN, NT, TN).

All three variants compute 32x32 output tiles of C[batch, row, col] using a 16x16
threadgroup (256 threads), where each thread accumulates a 2x2 register tile:
  - `tile_a` has shape [32, 16] and `tile_b` has shape [16, 32] in threadgroup memory.
  - Each thread loads 2 elements of A and 2 elements of B per K-tile (BK = 16),
    halving barrier overhead and global memory traffic vs 16x16 (1x1/thread) tiling.
  - Out-of-bounds loads (for dimensions not divisible by 32/16) are zero-padded
    in shared memory so the inner loop remains branch-free.
"""

from std.math import ceildiv
from std.memory import stack_allocation
from max.gpu import block_idx, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.tensor import GpuTensor

comptime BM = 32
comptime BN = 32
comptime BK = 16


def _matmul_kernel[
    trans_a: Bool,
    trans_b: Bool,
    accumulate: Bool,
](
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    c: Pointer[Float32, MutAnyOrigin],
    M: Int32,
    N: Int32,
    K: Int32,
):
    """Batched 2x2 register-blocked tiled matmul kernel.

    Grid: (ceildiv(N, 32), ceildiv(M, 32), batch)
    Block: (16, 16, 1)
    """
    var tile_a = stack_allocation[
        BM * BK, Float32, address_space = AddressSpace.SHARED
    ]()
    var tile_b = stack_allocation[
        BK * BN, Float32, address_space = AddressSpace.SHARED
    ]()

    var ba = Int(block_idx.z)
    var tx = Int(thread_idx.x)  # 0..15
    var ty = Int(thread_idx.y)  # 0..15

    var row0 = Int(block_idx.y) * BM + ty
    var row1 = row0 + 16
    var col0 = Int(block_idx.x) * BN + tx
    var col1 = col0 + 16

    var m_i = Int(M)
    var n_i = Int(N)
    var k_i = Int(K)

    var a_base = ba * m_i * k_i
    var b_base = ba * k_i * n_i
    var c_base = ba * m_i * n_i

    var acc00: Float32 = 0.0
    var acc01: Float32 = 0.0
    var acc10: Float32 = 0.0
    var acc11: Float32 = 0.0

    var num_tiles = ceildiv(k_i, BK)

    for t in range(num_tiles):
        var k_a = t * BK + tx
        var k_b = t * BK + ty

        # Load 2 rows of A into tile_a[32, 16]
        if k_a < k_i:
            if row0 < m_i:
                comptime if trans_a:
                    tile_a[unsafe_offset = ty * BK + tx] = a[unsafe_offset = a_base + k_a * m_i + row0]
                else:
                    tile_a[unsafe_offset = ty * BK + tx] = a[unsafe_offset = a_base + row0 * k_i + k_a]
            else:
                tile_a[unsafe_offset = ty * BK + tx] = 0.0

            if row1 < m_i:
                comptime if trans_a:
                    tile_a[unsafe_offset = (ty + 16) * BK + tx] = a[unsafe_offset = a_base + k_a * m_i + row1]
                else:
                    tile_a[unsafe_offset = (ty + 16) * BK + tx] = a[unsafe_offset = a_base + row1 * k_i + k_a]
            else:
                tile_a[unsafe_offset = (ty + 16) * BK + tx] = 0.0
        else:
            tile_a[unsafe_offset = ty * BK + tx] = 0.0
            tile_a[unsafe_offset = (ty + 16) * BK + tx] = 0.0

        # Load 2 cols of B into tile_b[16, 32]
        if k_b < k_i:
            if col0 < n_i:
                comptime if trans_b:
                    tile_b[unsafe_offset = ty * BN + tx] = b[unsafe_offset = b_base + col0 * k_i + k_b]
                else:
                    tile_b[unsafe_offset = ty * BN + tx] = b[unsafe_offset = b_base + k_b * n_i + col0]
            else:
                tile_b[unsafe_offset = ty * BN + tx] = 0.0

            if col1 < n_i:
                comptime if trans_b:
                    tile_b[unsafe_offset = ty * BN + (tx + 16)] = b[unsafe_offset = b_base + col1 * k_i + k_b]
                else:
                    tile_b[unsafe_offset = ty * BN + (tx + 16)] = b[unsafe_offset = b_base + k_b * n_i + col1]
            else:
                tile_b[unsafe_offset = ty * BN + (tx + 16)] = 0.0
        else:
            tile_b[unsafe_offset = ty * BN + tx] = 0.0
            tile_b[unsafe_offset = ty * BN + (tx + 16)] = 0.0

        barrier()

        for kk in range(BK):
            var a0 = tile_a[unsafe_offset = ty * BK + kk]
            var a1 = tile_a[unsafe_offset = (ty + 16) * BK + kk]
            var b0 = tile_b[unsafe_offset = kk * BN + tx]
            var b1 = tile_b[unsafe_offset = kk * BN + (tx + 16)]
            acc00 += a0 * b0
            acc01 += a0 * b1
            acc10 += a1 * b0
            acc11 += a1 * b1

        barrier()

    if row0 < m_i and col0 < n_i:
        var i00 = c_base + row0 * n_i + col0
        comptime if accumulate:
            c[unsafe_offset=i00] = c[unsafe_offset=i00] + acc00
        else:
            c[unsafe_offset=i00] = acc00
    if row0 < m_i and col1 < n_i:
        var i01 = c_base + row0 * n_i + col1
        comptime if accumulate:
            c[unsafe_offset=i01] = c[unsafe_offset=i01] + acc01
        else:
            c[unsafe_offset=i01] = acc01
    if row1 < m_i and col0 < n_i:
        var i10 = c_base + row1 * n_i + col0
        comptime if accumulate:
            c[unsafe_offset=i10] = c[unsafe_offset=i10] + acc10
        else:
            c[unsafe_offset=i10] = acc10
    if row1 < m_i and col1 < n_i:
        var i11 = c_base + row1 * n_i + col1
        comptime if accumulate:
            c[unsafe_offset=i11] = c[unsafe_offset=i11] + acc11
        else:
            c[unsafe_offset=i11] = acc11


def matmul_nn(
    ctx: DeviceContext,
    a: GpuTensor,
    b: GpuTensor,
    mut c: GpuTensor,
    M: Int,
    N: Int,
    K: Int,
    batch: Int = 1,
) raises:
    """Compute C = A @ B for batched matrices A[batch, M, K] and B[batch, K, N]."""
    ctx.enqueue_function[_matmul_kernel[False, False, False]](
        a.device_buffer,
        b.device_buffer,
        c.device_buffer,
        Int32(M),
        Int32(N),
        Int32(K),
        grid_dim=(ceildiv(N, BN), ceildiv(M, BM), batch),
        block_dim=(16, 16, 1),
    )


def matmul_nt(
    ctx: DeviceContext,
    a: GpuTensor,
    b: GpuTensor,
    mut c: GpuTensor,
    M: Int,
    N: Int,
    K: Int,
    batch: Int = 1,
) raises:
    """Compute C = A @ B^T for A[batch, M, K] and B[batch, N, K]."""
    ctx.enqueue_function[_matmul_kernel[False, True, False]](
        a.device_buffer,
        b.device_buffer,
        c.device_buffer,
        Int32(M),
        Int32(N),
        Int32(K),
        grid_dim=(ceildiv(N, BN), ceildiv(M, BM), batch),
        block_dim=(16, 16, 1),
    )


def matmul_tn(
    ctx: DeviceContext,
    a: GpuTensor,
    b: GpuTensor,
    mut c: GpuTensor,
    M: Int,
    N: Int,
    K: Int,
    batch: Int = 1,
    accumulate: Bool = False,
) raises:
    """Compute C = A^T @ B (or C += A^T @ B) for A[batch, K, M] and B[batch, K, N]."""
    if accumulate:
        ctx.enqueue_function[_matmul_kernel[True, False, True]](
            a.device_buffer,
            b.device_buffer,
            c.device_buffer,
            Int32(M),
            Int32(N),
            Int32(K),
            grid_dim=(ceildiv(N, BN), ceildiv(M, BM), batch),
            block_dim=(16, 16, 1),
        )
    else:
        ctx.enqueue_function[_matmul_kernel[True, False, False]](
            a.device_buffer,
            b.device_buffer,
            c.device_buffer,
            Int32(M),
            Int32(N),
            Int32(K),
            grid_dim=(ceildiv(N, BN), ceildiv(M, BM), batch),
            block_dim=(16, 16, 1),
        )
