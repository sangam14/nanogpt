"""Tiled Apple Silicon Metal GPU matrix multiplication kernels (NN, NT, TN).

All three variants use a 16x16 threadgroup tile in shared (threadgroup) memory:
  - Each threadgroup computes one 16x16 output tile of C[batch, row, col].
  - Along the K dimension, threads cooperatively load 16x16 tiles of A and B
    into threadgroup memory, synchronize with `barrier()`, and accumulate dot
    products before advancing to the next K tile.
  - Out-of-bounds loads (for matrix dimensions not divisible by 16) are
    zero-padded in shared memory so the inner loop remains branch-free.
"""

from std.math import ceildiv
from std.memory import stack_allocation
from max.gpu import block_idx, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from nanogpt.tensor import GpuTensor

comptime TILE = 16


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
    """Batched tiled matrix multiply kernel parameterized at compile time.

    Grid: (ceildiv(N, 16), ceildiv(M, 16), batch)
    Block: (16, 16, 1)
    """
    var tile_a = stack_allocation[
        TILE * TILE, Float32, address_space = AddressSpace.SHARED
    ]()
    var tile_b = stack_allocation[
        TILE * TILE, Float32, address_space = AddressSpace.SHARED
    ]()

    var ba = Int(block_idx.z)
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var row = Int(block_idx.y) * TILE + ty
    var col = Int(block_idx.x) * TILE + tx

    var m_i = Int(M)
    var n_i = Int(N)
    var k_i = Int(K)

    var a_base = ba * m_i * k_i
    var b_base = ba * k_i * n_i
    var c_base = ba * m_i * n_i

    var acc: Float32 = 0.0
    var num_tiles = ceildiv(k_i, TILE)

    for t in range(num_tiles):
        var k_a = t * TILE + tx
        var k_b = t * TILE + ty

        # Load A[row, k_a] (or A^T[row, k_a] = A[k_a, row]) into shared tile
        if row < m_i and k_a < k_i:
            comptime if trans_a:
                tile_a[unsafe_offset = ty * TILE + tx] = a[unsafe_offset = a_base + k_a * m_i + row]
            else:
                tile_a[unsafe_offset = ty * TILE + tx] = a[unsafe_offset = a_base + row * k_i + k_a]
        else:
            tile_a[unsafe_offset = ty * TILE + tx] = 0.0

        # Load B[k_b, col] (or B^T[k_b, col] = B[col, k_b]) into shared tile
        if k_b < k_i and col < n_i:
            comptime if trans_b:
                tile_b[unsafe_offset = ty * TILE + tx] = b[unsafe_offset = b_base + col * k_i + k_b]
            else:
                tile_b[unsafe_offset = ty * TILE + tx] = b[unsafe_offset = b_base + k_b * n_i + col]
        else:
            tile_b[unsafe_offset = ty * TILE + tx] = 0.0

        barrier()

        for kk in range(TILE):
            acc += tile_a[unsafe_offset = ty * TILE + kk] * tile_b[unsafe_offset = kk * TILE + tx]

        barrier()

    if row < m_i and col < n_i:
        var out_idx = c_base + row * n_i + col
        comptime if accumulate:
            c[unsafe_offset=out_idx] = c[unsafe_offset=out_idx] + acc
        else:
            c[unsafe_offset=out_idx] = acc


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
        grid_dim=(ceildiv(N, TILE), ceildiv(M, TILE), batch),
        block_dim=(TILE, TILE, 1),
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
        grid_dim=(ceildiv(N, TILE), ceildiv(M, TILE), batch),
        block_dim=(TILE, TILE, 1),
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
            grid_dim=(ceildiv(N, TILE), ceildiv(M, TILE), batch),
            block_dim=(TILE, TILE, 1),
        )
    else:
        ctx.enqueue_function[_matmul_kernel[True, False, False]](
            a.device_buffer,
            b.device_buffer,
            c.device_buffer,
            Int32(M),
            Int32(N),
            Int32(K),
            grid_dim=(ceildiv(N, TILE), ceildiv(M, TILE), batch),
            block_dim=(TILE, TILE, 1),
        )
