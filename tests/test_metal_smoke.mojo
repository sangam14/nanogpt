from std.sys import has_accelerator
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_idx, block_dim, thread_idx


def vector_add_kernel(
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        out_ptr[unsafe_offset=idx] = a[unsafe_offset=idx] + b[unsafe_offset=idx]


def main() raises:
    comptime if not has_accelerator():
        raise Error("No compatible GPU accelerator found (expected Apple Silicon Metal).")

    comptime N = 256
    var ctx = DeviceContext()
    var a_host = ctx.enqueue_create_host_buffer[DType.float32](N)
    var b_host = ctx.enqueue_create_host_buffer[DType.float32](N)
    var out_host = ctx.enqueue_create_host_buffer[DType.float32](N)

    for i in range(N):
        a_host[i] = Float32(i)
        b_host[i] = Float32(i * 2)

    var a_dev = ctx.enqueue_create_buffer[DType.float32](N)
    var b_dev = ctx.enqueue_create_buffer[DType.float32](N)
    var out_dev = ctx.enqueue_create_buffer[DType.float32](N)

    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)

    comptime BLOCK = 64
    var grid = ceildiv(N, BLOCK)
    ctx.enqueue_function[vector_add_kernel](
        a_dev,
        b_dev,
        out_dev,
        Int32(N),
        grid_dim=grid,
        block_dim=BLOCK,
    )

    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        var expected = Float32(i * 3)
        if out_host[i] != expected:
            raise Error("Mismatch at index " + String(i))

    print("Metal GPU smoke test PASSED (256 float32 vector_add)!")
