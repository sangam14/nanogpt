from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.tensor import GpuTensor


def test_configs() raises:
    var shake = GPTConfig.shakespeare_char_default()
    if shake.n_layer != 6 or shake.n_head != 6 or shake.n_embd != 384:
        raise Error("Unexpected shakespeare_char_default dimensions")

    var gpt2 = GPTConfig.gpt2_124m()
    if gpt2.vocab_size != 50257 or gpt2.block_size != 1024 or gpt2.n_layer != 12:
        raise Error("Unexpected gpt2_124m dimensions")

    var tc = TrainConfig()
    if tc.batch_size <= 0 or tc.learning_rate <= 0.0:
        raise Error("Unexpected TrainConfig defaults")


def test_tensor_roundtrip(ctx: DeviceContext) raises:
    var data = List[Float32]()
    for i in range(12):
        data.append(Float32(i) * 0.5 - 1.0)

    var t = GpuTensor.from_host(ctx, data, 3, 4)
    if t.numel() != 12 or t.ndim != 2 or t.d0 != 3 or t.d1 != 4:
        raise Error("Unexpected shape or numel")

    var back = t.to_host(ctx)
    if len(back) != 12:
        raise Error("Unexpected host length")
    for i in range(12):
        if back[i] != data[i]:
            raise Error("Roundtrip mismatch at " + String(i))


def test_tensor_zeros(ctx: DeviceContext) raises:
    var t = GpuTensor.zeros(ctx, 2, 3, 4)
    if t.numel() != 24 or t.ndim != 3:
        raise Error("Unexpected 3D zeros shape")

    var back = t.to_host(ctx)
    for i in range(24):
        if back[i] != 0.0:
            raise Error("Expected 0.0 at index " + String(i))


def test_tensor_invalid_shape(ctx: DeviceContext) raises:
    var raised = False
    try:
        var _ = GpuTensor.zeros(ctx, 4, 0)
    except:
        raised = True
    if not raised:
        raise Error("Expected error for zero dimension")

    raised = False
    try:
        var data = List[Float32]()
        data.append(1.0)
        var _ = GpuTensor.from_host(ctx, data, 2, 2)
    except:
        raised = True
    if not raised:
        raise Error("Expected error for mismatched host data length")


def test_tensor_slice_to_host(ctx: DeviceContext) raises:
    var data = List[Float32]()
    for i in range(12):
        data.append(Float32(i))
    var t = GpuTensor.from_host(ctx, data, 3, 4)
    var s = t.slice_to_host(ctx, 4, 4)
    if len(s) != 4:
        raise Error("Expected slice length 4")
    for i in range(4):
        if s[i] != Float32(4 + i):
            raise Error("Slice mismatch at " + String(i))


def main() raises:
    var ctx = DeviceContext()
    test_configs()
    test_tensor_roundtrip(ctx)
    test_tensor_zeros(ctx)
    test_tensor_invalid_shape(ctx)
    test_tensor_slice_to_host(ctx)
    print("test_tensor PASSED!")
