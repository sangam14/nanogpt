"""Rotary Position Embedding (RoPE) Metal GPU kernels (Su et al. 2021).

Rotates adjacent channel pairs `(2i, 2i+1)` of `x[B * n_head, T, hs]` in-place
by angle `theta = (t + pos_offset) * base^(-2i / hs)`:
  Forward:
    y0 = x0 * cos(theta) - x1 * sin(theta)
    y1 = x0 * sin(theta) + x1 * cos(theta)
  Backward (transpose rotation):
    dx0 =  dy0 * cos(theta) + dy1 * sin(theta)
    dx1 = -dy0 * sin(theta) + dy1 * cos(theta)
"""

from std.math import ceildiv, cos, sin
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from nanogpt.tensor import GpuTensor

comptime ROPE_BLOCK = 256


def _rope_kernel[
    backward: Bool
](
    x: Pointer[Float32, MutAnyOrigin],
    BH: Int32,
    T: Int32,
    hs: Int32,
    pos_offset: Int32,
    theta_base: Float32,
):
    var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
    var bh_i = Int(BH)
    var t_i = Int(T)
    var hs_i = Int(hs)
    var half = hs_i // 2
    var total = bh_i * t_i * half
    if gid < total:
        var i = gid % half
        var tmp = gid // half
        var t = tmp % t_i
        var bh = tmp // t_i

        var pos = Float32(t + Int(pos_offset))
        var freq = Float32(1.0) / (theta_base ** (Float32(2 * i) / Float32(hs_i)))
        var ang = pos * freq
        var c = cos(ang)
        var s = sin(ang)

        var base = (bh * t_i + t) * hs_i + 2 * i
        var x0 = x[unsafe_offset=base]
        var x1 = x[unsafe_offset = base + 1]
        comptime if backward:
            x[unsafe_offset=base] = x0 * c + x1 * s
            x[unsafe_offset = base + 1] = -x0 * s + x1 * c
        else:
            x[unsafe_offset=base] = x0 * c - x1 * s
            x[unsafe_offset = base + 1] = x0 * s + x1 * c


def rope_fwd(
    ctx: DeviceContext,
    mut x: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    hs: Int,
    pos_offset: Int = 0,
    theta_base: Float32 = 10000.0,
) raises:
    """Apply RoPE rotation in-place to `x[B * n_head, T, hs]`."""
    var total = B * n_head * T * (hs // 2)
    ctx.enqueue_function[_rope_kernel[False]](
        x.device_buffer,
        Int32(B * n_head),
        Int32(T),
        Int32(hs),
        Int32(pos_offset),
        theta_base,
        grid_dim=ceildiv(total, ROPE_BLOCK),
        block_dim=ROPE_BLOCK,
    )


def rope_bwd(
    ctx: DeviceContext,
    mut dx: GpuTensor,
    B: Int,
    n_head: Int,
    T: Int,
    hs: Int,
    pos_offset: Int = 0,
    theta_base: Float32 = 10000.0,
) raises:
    """Apply inverse RoPE rotation in-place to `dx[B * n_head, T, hs]`."""
    var total = B * n_head * T * (hs // 2)
    ctx.enqueue_function[_rope_kernel[True]](
        dx.device_buffer,
        Int32(B * n_head),
        Int32(T),
        Int32(hs),
        Int32(pos_offset),
        theta_base,
        grid_dim=ceildiv(total, ROPE_BLOCK),
        block_dim=ROPE_BLOCK,
    )
