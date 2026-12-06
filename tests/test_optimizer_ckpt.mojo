from std.math import sqrt
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import GPT
from nanogpt.kernels.optimizer import grad_norm_sq, scale_tensor, adamw_step
from nanogpt.train import AdamWState, step_adamw
from nanogpt.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    save_checkpoint_with_opt,
    load_checkpoint_with_opt,
)


def test_adamw_parity(ctx: DeviceContext) raises:
    comptime N = 16
    var p_h = List[Float32]()
    var g_h = List[Float32]()
    var m_h = List[Float32]()
    var v_h = List[Float32]()
    for i in range(N):
        p_h.append(Float32(i - 8) * 0.1)
        g_h.append(Float32((i % 5) - 2) * 0.05)
        m_h.append(0.0)
        v_h.append(0.0)

    var p_d = GpuTensor.from_host(ctx, p_h, N)
    var g_d = GpuTensor.from_host(ctx, g_h, N)
    var m_d = GpuTensor.zeros(ctx, N)
    var v_d = GpuTensor.zeros(ctx, N)

    var lr: Float32 = 1e-3
    var beta1: Float32 = 0.9
    var beta2: Float32 = 0.99
    var eps: Float32 = 1e-8
    var wd: Float32 = 0.1

    for step in range(1, 4):
        adamw_step(ctx, p_d, g_d, m_d, v_d, lr, beta1, beta2, eps, wd, step)

        var bc1 = Float32(1.0) - beta1 ** Float32(step)
        var bc2 = Float32(1.0) - beta2 ** Float32(step)
        for i in range(N):
            m_h[i] = beta1 * m_h[i] + (Float32(1.0) - beta1) * g_h[i]
            v_h[i] = beta2 * v_h[i] + (Float32(1.0) - beta2) * g_h[i] * g_h[i]
            var m_hat = m_h[i] / bc1
            var v_hat = v_h[i] / bc2
            p_h[i] = p_h[i] * (Float32(1.0) - lr * wd) - lr * m_hat / (sqrt(v_hat) + eps)

    var p_gpu = p_d.to_host(ctx)
    for i in range(N):
        var diff = p_gpu[i] - p_h[i]
        if diff < 0.0:
            diff = -diff
        if diff >= 1e-5:
            raise Error("AdamW mismatch at " + String(i))


def test_grad_clip(ctx: DeviceContext) raises:
    var g_h = List[Float32]()
    g_h.append(3.0)
    g_h.append(4.0)
    var g_d = GpuTensor.from_host(ctx, g_h, 2)
    var nsq = grad_norm_sq(ctx, g_d)
    var norm = sqrt(nsq)
    if norm < 4.999 or norm > 5.001:
        raise Error("Expected norm 5.0, got " + String(norm))
    scale_tensor(ctx, g_d, Float32(1.0) / norm)
    var clipped_norm = sqrt(grad_norm_sq(ctx, g_d))
    if clipped_norm < 0.999 or clipped_norm > 1.001:
        raise Error("Expected clipped norm 1.0, got " + String(clipped_norm))


def test_checkpoint_roundtrip(ctx: DeviceContext) raises:
    var cfg = GPTConfig(block_size=8, vocab_size=11, n_layer=2, n_head=2, n_embd=16, dropout=0.0, bias=True)
    var gpt = GPT.create(ctx, cfg, batch_size=2, seq_len=4)
    gpt.init_weights(ctx, 777)

    var idx = List[Int32]()
    var targets = List[Int32]()
    for i in range(8):
        idx.append(Int32(i % 11))
        targets.append(Int32((i + 1) % 11))
    var loss_before = gpt.forward(ctx, idx, targets, False, 0)

    var ckpt_path = "/tmp/nanogpt_test_ckpt.bin"
    save_checkpoint(ctx, ckpt_path, gpt, 42, loss_before)

    var loaded = load_checkpoint(ctx, ckpt_path, batch_size=2, seq_len=4)
    if loaded[1] != 42:
        raise Error("Expected step 42")
    var loss_after = loaded[0].forward(ctx, idx, targets, False, 0)
    var diff = loss_after - loss_before
    if diff < 0.0:
        diff = -diff
    if diff >= 1e-6:
        raise Error("Checkpoint roundtrip loss mismatch")


def test_checkpoint_invalid_magic(ctx: DeviceContext) raises:
    var bad_path = "/tmp/nanogpt_bad_ckpt.bin"
    var garbage = List[UInt8]()
    for i in range(64):
        garbage.append(UInt8(i))
    with open(bad_path, "w") as f:
        f.write_bytes(garbage)

    var raised = False
    try:
        var _ = load_checkpoint(ctx, bad_path, batch_size=1, seq_len=4)
    except:
        raised = True
    if not raised:
        raise Error("Expected error on invalid checkpoint magic")


def test_checkpoint_auto_seq_len_and_validation(ctx: DeviceContext) raises:
    var cfg = GPTConfig(block_size=8, vocab_size=11, n_layer=1, n_head=2, n_embd=16, dropout=0.0, bias=False)
    var gpt = GPT.create(ctx, cfg, batch_size=1, seq_len=4)
    gpt.init_weights(ctx, 11)
    var ckpt_path = "/tmp/nanogpt_test_auto_seq.bin"
    save_checkpoint(ctx, ckpt_path, gpt, 5, 1.25)

    # seq_len=0 should auto-size to cfg.block_size
    var loaded = load_checkpoint(ctx, ckpt_path, batch_size=1, seq_len=0)
    if loaded[0].max_seq_len != 8:
        raise Error("Expected max_seq_len == block_size (8)")

    # Trailing bytes should be rejected
    var raw: List[UInt8]
    with open(ckpt_path, "r") as f:
        raw = f.read_bytes()
    raw.append(UInt8(0))
    var trailing_path = "/tmp/nanogpt_test_trailing.bin"
    with open(trailing_path, "w") as f:
        f.write_bytes(raw)
    var raised = False
    try:
        var _ = load_checkpoint(ctx, trailing_path, batch_size=1, seq_len=0)
    except:
        raised = True
    if not raised:
        raise Error("Expected error on trailing checkpoint bytes")

    # n_head=0 in valid NGPT header should raise cleanly (no SIGFPE)
    var bad_hdr = List[UInt8]()
    bad_hdr.append(UInt8(ord("N")))
    bad_hdr.append(UInt8(ord("G")))
    bad_hdr.append(UInt8(ord("P")))
    bad_hdr.append(UInt8(ord("T")))
    # version=1, block_size=8, vocab_size=11, n_layer=1, n_head=0, n_embd=16
    var fields = List[Int32]()
    fields.append(1)
    fields.append(8)
    fields.append(11)
    fields.append(1)
    fields.append(0)
    fields.append(16)
    fields.append(0)
    fields.append(0)
    fields.append(0)
    fields.append(0)
    fields.append(0)
    for k in range(len(fields)):
        var v = fields[k]
        bad_hdr.append(UInt8(v & 0xFF))
        bad_hdr.append(UInt8((v >> 8) & 0xFF))
        bad_hdr.append(UInt8((v >> 16) & 0xFF))
        bad_hdr.append(UInt8((v >> 24) & 0xFF))
    var bad_cfg_path = "/tmp/nanogpt_test_bad_cfg.bin"
    with open(bad_cfg_path, "w") as f:
        f.write_bytes(bad_hdr)
    raised = False
    try:
        var _ = load_checkpoint(ctx, bad_cfg_path, batch_size=1, seq_len=0)
    except:
        raised = True
    if not raised:
        raise Error("Expected error on n_head=0 in checkpoint header")


def test_checkpoint_with_optimizer_state(ctx: DeviceContext) raises:
    var cfg = GPTConfig(block_size=8, vocab_size=11, n_layer=1, n_head=2, n_embd=16, dropout=0.0, bias=False)
    var gpt = GPT.create(ctx, cfg, batch_size=1, seq_len=4)
    gpt.init_weights(ctx, 123)
    var opt = AdamWState.create(ctx, cfg)
    # Put non-zero values into opt.m.wte and opt.v.wte
    var m_vals = List[Float32]()
    for i in range(gpt.params.wte.numel()):
        m_vals.append(Float32(i) * 0.01)
    var tmp_m = GpuTensor.from_host(ctx, m_vals, gpt.params.wte.d0, gpt.params.wte.d1)
    ctx.enqueue_copy(opt.m.wte.device_buffer, tmp_m.device_buffer)
    ctx.synchronize()

    var ckpt_path = "/tmp/nanogpt_test_opt_ckpt.bin"
    save_checkpoint_with_opt(ctx, ckpt_path, gpt, opt, 10, 2.5)

    var res = load_checkpoint_with_opt(ctx, ckpt_path, batch_size=1, seq_len=4)
    if res[2] != 10:
        raise Error("Expected step 10")
    var loaded_m = res[1].m.wte.to_host(ctx)
    for i in range(len(m_vals)):
        var diff = loaded_m[i] - m_vals[i]
        if diff < 0.0:
            diff = -diff
        if diff >= 1e-6:
            raise Error("Optimizer state m.wte mismatch at " + String(i))


def main() raises:
    var ctx = DeviceContext()
    test_adamw_parity(ctx)
    test_grad_clip(ctx)
    test_checkpoint_roundtrip(ctx)
    test_checkpoint_invalid_magic(ctx)
    test_checkpoint_auto_seq_len_and_validation(ctx)
    test_checkpoint_with_optimizer_state(ctx)
    print("test_optimizer_ckpt PASSED!")
