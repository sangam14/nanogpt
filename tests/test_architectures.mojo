from max.gpu.host import DeviceContext
from nanogpt.config import TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.train import get_lr
from nanogpt.architectures.mlp_mixer import MLPMixerConfig, MLPMixer, step_mixer_adamw


def test_mlp_mixer(ctx: DeviceContext) raises:
    var cfg = MLPMixerConfig(
        img_size=8, patch_size=4, in_chans=3, num_classes=4,
        n_layer=2, n_embd=16, token_mlp_dim=8, channel_mlp_dim=32,
    )
    var B = 2
    var m = MLPMixer.create(ctx, cfg, B)
    m.init_weights(ctx, 42)

    var imgs = List[Float32]()
    for i in range(B * 8 * 8 * 3):
        imgs.append(Float32((i % 11) - 5) * 0.1)
    var labels = List[Int32]()
    labels.append(1); labels.append(3)

    m.zero_grad(ctx)
    var _ = m.forward(ctx, imgs, labels)
    m.backward(ctx)

    # Finite-diff check on blocks[0].tok_fc_w[3]
    var g = m.grads.blocks[0].tok_fc_w.to_host(ctx)[3]
    var orig = m.params.blocks[0].tok_fc_w.to_host(ctx)
    var eps = Float32(1e-3)
    var p = orig.copy(); p[3] += eps
    var mn = orig.copy(); mn[3] -= eps
    var tp = GpuTensor.from_host(ctx, p, m.params.blocks[0].tok_fc_w.d0, m.params.blocks[0].tok_fc_w.d1)
    ctx.enqueue_copy(m.params.blocks[0].tok_fc_w.device_buffer, tp.device_buffer); ctx.synchronize()
    var lp = m.forward(ctx, imgs, labels)
    var tm = GpuTensor.from_host(ctx, mn, m.params.blocks[0].tok_fc_w.d0, m.params.blocks[0].tok_fc_w.d1)
    ctx.enqueue_copy(m.params.blocks[0].tok_fc_w.device_buffer, tm.device_buffer); ctx.synchronize()
    var lm = m.forward(ctx, imgs, labels)
    var to = GpuTensor.from_host(ctx, orig, m.params.blocks[0].tok_fc_w.d0, m.params.blocks[0].tok_fc_w.d1)
    ctx.enqueue_copy(m.params.blocks[0].tok_fc_w.device_buffer, to.device_buffer); ctx.synchronize()
    var num_g = (lp - lm) / (Float32(2.0) * eps)
    if abs(num_g - g) >= 2e-2:
        raise Error("MLPMixer finite-diff mismatch: analytical=" + String(g) + " num=" + String(num_g))

    # Overfit test
    var tc = TrainConfig(batch_size=B, max_iters=50, learning_rate=1e-2, min_lr=1e-2, warmup_iters=0, lr_decay_iters=50, weight_decay=0.0)
    var init_l = Float32(0.0)
    var final_l = Float32(0.0)
    for step in range(1, 51):
        m.zero_grad(ctx)
        var l = m.forward(ctx, imgs, labels)
        if step == 1:
            init_l = l
        m.backward(ctx)
        step_mixer_adamw(ctx, m, get_lr(step, tc), tc, step)
        final_l = l
    if final_l >= 0.1 or final_l >= init_l * 0.1:
        raise Error("MLPMixer failed to overfit")


def main() raises:
    var ctx = DeviceContext()
    test_mlp_mixer(ctx)
    print("test_architectures PASSED!")
