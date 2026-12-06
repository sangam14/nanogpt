from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.mtp import MTPModel, MTPAdamWState, step_mtp_adamw
from nanogpt.train import get_lr


def _perturb_mtp_check(
    ctx: DeviceContext,
    mut mtp: MTPModel,
    head_idx: Int,
    grad_val: Float32,
    idx: List[Int32],
    targets: List[Int32],
    elem_idx: Int,
    label: String,
) raises:
    var orig = mtp.mtp_heads[head_idx].c_attn_w.to_host(ctx)
    var eps = Float32(1e-3)

    var plus = orig.copy(); plus[elem_idx] = orig[elem_idx] + eps
    var tp = GpuTensor.from_host(ctx, plus, mtp.mtp_heads[head_idx].c_attn_w.d0, mtp.mtp_heads[head_idx].c_attn_w.d1)
    ctx.enqueue_copy(mtp.mtp_heads[head_idx].c_attn_w.device_buffer, tp.device_buffer); ctx.synchronize()
    var l_plus = mtp.forward_mtp(ctx, idx, targets, False, 0)

    var minus = orig.copy(); minus[elem_idx] = orig[elem_idx] - eps
    var tm = GpuTensor.from_host(ctx, minus, mtp.mtp_heads[head_idx].c_attn_w.d0, mtp.mtp_heads[head_idx].c_attn_w.d1)
    ctx.enqueue_copy(mtp.mtp_heads[head_idx].c_attn_w.device_buffer, tm.device_buffer); ctx.synchronize()
    var l_minus = mtp.forward_mtp(ctx, idx, targets, False, 0)

    var to = GpuTensor.from_host(ctx, orig, mtp.mtp_heads[head_idx].c_attn_w.d0, mtp.mtp_heads[head_idx].c_attn_w.d1)
    ctx.enqueue_copy(mtp.mtp_heads[head_idx].c_attn_w.device_buffer, to.device_buffer); ctx.synchronize()

    var num_grad = (l_plus - l_minus) / (Float32(2.0) * eps)
    if abs(num_grad - grad_val) >= 2e-2:
        raise Error(
            label
            + " finite-diff mismatch: analytical="
            + String(grad_val)
            + " numerical="
            + String(num_grad)
        )


def test_mtp_finite_diff_and_overfit(ctx: DeviceContext) raises:
    var cfg = GPTConfig(
        block_size=8,
        vocab_size=11,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
        use_rope=True,
        mtp_n=3,
    )
    var B = 2
    var T = 4
    var mtp = MTPModel.create(ctx, cfg, B, T)
    mtp.init_weights(ctx, 1337)

    var idx = List[Int32]()
    # targets has length B * (T + mtp_n - 1) or B * T * mtp_n: we pass flat targets[B * T * mtp_n]
    var targets = List[Int32]()
    for b in range(B):
        for t in range(T):
            idx.append(Int32((b * 3 + t) % 11))
    for k in range(cfg.mtp_n):
        for b in range(B):
            for t in range(T):
                targets.append(Int32((b * 3 + t + 1 + k) % 11))

    mtp.zero_grad(ctx)
    var _ = mtp.forward_mtp(ctx, idx, targets, False, 0)
    mtp.backward_mtp(ctx)

    var g_head0 = mtp.mtp_grads[0].c_attn_w.to_host(ctx)
    var g_head1 = mtp.mtp_grads[1].c_attn_w.to_host(ctx)
    _perturb_mtp_check(ctx, mtp, 0, g_head0[5], idx, targets, 5, "mtp_head0.c_attn_w[5]")
    _perturb_mtp_check(ctx, mtp, 1, g_head1[5], idx, targets, 5, "mtp_head1.c_attn_w[5]")

    # Overfit test
    var opt = MTPAdamWState.create(ctx, cfg)
    var tc = TrainConfig(
        batch_size=B,
        max_iters=50,
        learning_rate=1e-2,
        min_lr=1e-2,
        warmup_iters=0,
        lr_decay_iters=50,
        weight_decay=0.0,
        grad_clip=1.0,
    )
    var init_loss = Float32(0.0)
    var final_loss = Float32(0.0)
    for step in range(1, 51):
        mtp.zero_grad(ctx)
        var loss = mtp.forward_mtp(ctx, idx, targets, True, UInt64(step))
        if step == 1:
            init_loss = loss
        mtp.backward_mtp(ctx)
        step_mtp_adamw(ctx, mtp, opt, get_lr(step, tc), tc, step)
        final_loss = loss

    if final_loss >= 0.15 or final_loss >= init_loss * 0.15:
        raise Error("MTP failed to overfit: init=" + String(init_loss) + " final=" + String(final_loss))


def main() raises:
    var ctx = DeviceContext()
    test_mtp_finite_diff_and_overfit(ctx)
    print("test_mtp PASSED!")
