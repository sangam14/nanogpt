"""GPU-resident float32 tensor abstraction backed by Metal DeviceBuffer."""

from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_idx, block_dim, thread_idx


def _fill_zero_kernel(buf: Pointer[Float32, MutAnyOrigin], n: Int32):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(n):
        buf[unsafe_offset=idx] = 0.0


def _copy_slice_kernel(
    src: Pointer[Float32, ImmutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    offset: Int32,
    count: Int32,
):
    var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if idx < Int(count):
        dst[unsafe_offset=idx] = src[unsafe_offset = Int(offset) + idx]


def _validate_shape(
    d0: Int, d1: Int, d2: Int, d3: Int
) raises -> Tuple[Int, Int, Int, Int, Int]:
    """Validate up to 4 tensor dimensions and return (ndim, d0, d1, d2, d3)."""
    if d0 <= 0:
        raise Error("GpuTensor dimension 0 must be > 0, got " + String(d0))
    if d1 == -1:
        if d2 != -1 or d3 != -1:
            raise Error("GpuTensor: trailing dimensions must be -1 when d1 is -1")
        return (1, d0, 1, 1, 1)
    if d1 <= 0:
        raise Error("GpuTensor dimension 1 must be > 0, got " + String(d1))
    if d2 == -1:
        if d3 != -1:
            raise Error("GpuTensor: d3 must be -1 when d2 is -1")
        return (2, d0, d1, 1, 1)
    if d2 <= 0:
        raise Error("GpuTensor dimension 2 must be > 0, got " + String(d2))
    if d3 == -1:
        return (3, d0, d1, d2, 1)
    if d3 <= 0:
        raise Error("GpuTensor dimension 3 must be > 0, got " + String(d3))
    return (4, d0, d1, d2, d3)


struct GpuTensor(Movable):
    """Contiguous row-major float32 tensor residing on the Metal GPU.

    Shape invariants:
    - Up to 4 logical dimensions `(d0, d1, d2, d3)` with `ndim` in `1..4`.
    - Unused trailing dimensions are stored as `1` so `numel() == d0 * d1 * d2 * d3`.
    - Memory layout is row-major (C-contiguous), last dimension stride = 1.
    """

    var ndim: Int
    var d0: Int
    var d1: Int
    var d2: Int
    var d3: Int
    var device_buffer: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        ndim: Int,
        d0: Int,
        d1: Int,
        d2: Int,
        d3: Int,
        var device_buffer: DeviceBuffer[DType.float32],
    ):
        self.ndim = ndim
        self.d0 = d0
        self.d1 = d1
        self.d2 = d2
        self.d3 = d3
        self.device_buffer = device_buffer^

    def numel(self) -> Int:
        """Total number of float32 elements in the tensor."""
        return self.d0 * self.d1 * self.d2 * self.d3

    @staticmethod
    def zeros(
        ctx: DeviceContext,
        d0: Int,
        d1: Int = -1,
        d2: Int = -1,
        d3: Int = -1,
    ) raises -> GpuTensor:
        """Allocate a zero-initialized float32 tensor on the Metal GPU."""
        var shape = _validate_shape(d0, d1, d2, d3)
        var ndim = shape[0]
        var s0 = shape[1]
        var s1 = shape[2]
        var s2 = shape[3]
        var s3 = shape[4]
        var n = s0 * s1 * s2 * s3
        var buf = ctx.enqueue_create_buffer[DType.float32](n)
        comptime BLOCK = 256
        ctx.enqueue_function[_fill_zero_kernel](
            buf,
            Int32(n),
            grid_dim=ceildiv(n, BLOCK),
            block_dim=BLOCK,
        )
        return GpuTensor(ndim, s0, s1, s2, s3, buf^)

    def zero_(mut self, ctx: DeviceContext) raises:
        """Zero all elements of this tensor in-place on the GPU."""
        var n = self.numel()
        comptime BLOCK = 256
        ctx.enqueue_function[_fill_zero_kernel](
            self.device_buffer,
            Int32(n),
            grid_dim=ceildiv(n, BLOCK),
            block_dim=BLOCK,
        )

    @staticmethod
    def from_host(
        ctx: DeviceContext,
        data: List[Float32],
        d0: Int,
        d1: Int = -1,
        d2: Int = -1,
        d3: Int = -1,
    ) raises -> GpuTensor:
        """Allocate a GPU tensor and copy `data` from host memory."""
        var shape = _validate_shape(d0, d1, d2, d3)
        var ndim = shape[0]
        var s0 = shape[1]
        var s1 = shape[2]
        var s2 = shape[3]
        var s3 = shape[4]
        var n = s0 * s1 * s2 * s3
        if len(data) != n:
            raise Error(
                "GpuTensor.from_host: expected "
                + String(n)
                + " elements, got "
                + String(len(data))
            )
        var host_buf = ctx.enqueue_create_host_buffer[DType.float32](n)
        for i in range(n):
            host_buf[i] = data[i]
        var dev_buf = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_copy(dev_buf, host_buf)
        ctx.synchronize()
        return GpuTensor(ndim, s0, s1, s2, s3, dev_buf^)

    def to_host(self, ctx: DeviceContext) raises -> List[Float32]:
        """Copy tensor contents from GPU to a host `List[Float32]`."""
        var n = self.numel()
        var host_buf = ctx.enqueue_create_host_buffer[DType.float32](n)
        ctx.enqueue_copy(host_buf, self.device_buffer)
        ctx.synchronize()
        var out_list = List[Float32](capacity=n)
        for i in range(n):
            out_list.append(host_buf[i])
        return out_list^

    def slice_to_host(
        self, ctx: DeviceContext, offset: Int, count: Int
    ) raises -> List[Float32]:
        """Copy `count` elements starting at `offset` from GPU to host."""
        var n = self.numel()
        if offset < 0 or count <= 0 or offset + count > n:
            raise Error("GpuTensor.slice_to_host: slice out of bounds")
        var tmp_dev = ctx.enqueue_create_buffer[DType.float32](count)
        comptime BLOCK = 256
        ctx.enqueue_function[_copy_slice_kernel](
            self.device_buffer,
            tmp_dev,
            Int32(offset),
            Int32(count),
            grid_dim=ceildiv(count, BLOCK),
            block_dim=BLOCK,
        )
        var host_buf = ctx.enqueue_create_host_buffer[DType.float32](count)
        ctx.enqueue_copy(host_buf, tmp_dev)
        ctx.synchronize()
        var out_list = List[Float32](capacity=count)
        for i in range(count):
            out_list.append(host_buf[i])
        return out_list^
