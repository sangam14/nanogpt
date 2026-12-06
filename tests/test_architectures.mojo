from max.gpu.host import DeviceContext
from nanogpt.config import TrainConfig
from nanogpt.tensor import GpuTensor
from nanogpt.train import get_lr
from nanogpt.architectures.mlp_mixer import MLPMixerConfig, MLPMixer, step_mixer_adamw
from nanogpt.architectures.rnn_lstm import RNNConfig, RNNLM, step_rnn_adamw, LSTMLM, step_lstm_adamw
from nanogpt.architectures.resnet import ResNetConfig, ResNet, step_resnet_adamw
from nanogpt.architectures.dit import DiTConfig, DiT, step_dit_adamw
from nanogpt.architectures.moe import MoEConfig, MoELM, step_moe_adamw
from nanogpt.architectures.mamba import MambaConfig, MambaLM, step_mamba_adamw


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


def test_rnn_and_lstm(ctx: DeviceContext) raises:
    var cfg = RNNConfig(vocab_size=10, n_embd=8, hidden_size=16)
    var B = 2
    var T = 5
    var idx = List[Int32]()
    var targets = List[Int32]()
    for b in range(B):
        for t in range(T):
            idx.append(Int32((b * 3 + t) % 10))
            targets.append(Int32((b * 3 + t + 1) % 10))

    # 1. RNN finite-diff + overfit
    var rnn = RNNLM.create(ctx, cfg, B, T)
    rnn.init_weights(ctx, 42)
    rnn.zero_grad(ctx)
    var _ = rnn.forward(ctx, idx, targets)
    rnn.backward(ctx)

    var g_whh = rnn.grads.w_hh.to_host(ctx)[5]
    var orig = rnn.params.w_hh.to_host(ctx)
    var eps = Float32(1e-3)
    var p = orig.copy(); p[5] += eps
    var mn = orig.copy(); mn[5] -= eps
    var tp = GpuTensor.from_host(ctx, p, cfg.hidden_size, cfg.hidden_size)
    ctx.enqueue_copy(rnn.params.w_hh.device_buffer, tp.device_buffer); ctx.synchronize()
    var lp = rnn.forward(ctx, idx, targets)
    var tm = GpuTensor.from_host(ctx, mn, cfg.hidden_size, cfg.hidden_size)
    ctx.enqueue_copy(rnn.params.w_hh.device_buffer, tm.device_buffer); ctx.synchronize()
    var lm = rnn.forward(ctx, idx, targets)
    var to = GpuTensor.from_host(ctx, orig, cfg.hidden_size, cfg.hidden_size)
    ctx.enqueue_copy(rnn.params.w_hh.device_buffer, to.device_buffer); ctx.synchronize()
    if abs((lp - lm) / (Float32(2.0) * eps) - g_whh) >= 2e-2:
        raise Error("RNN w_hh finite-diff mismatch")

    var tc = TrainConfig(batch_size=B, max_iters=50, learning_rate=2e-2, min_lr=2e-2, warmup_iters=0, lr_decay_iters=50, weight_decay=0.0)
    var l_rnn = Float32(0.0)
    for step in range(1, 51):
        rnn.zero_grad(ctx)
        l_rnn = rnn.forward(ctx, idx, targets)
        rnn.backward(ctx)
        step_rnn_adamw(ctx, rnn, get_lr(step, tc), tc, step)
    if l_rnn >= 0.15:
        raise Error("RNN failed to overfit: " + String(l_rnn))

    # 2. LSTM finite-diff + overfit
    var lstm = LSTMLM.create(ctx, cfg, B, T)
    lstm.init_weights(ctx, 42)
    lstm.zero_grad(ctx)
    var _ = lstm.forward(ctx, idx, targets)
    lstm.backward(ctx)

    var g_lwhh = lstm.grads.w_hh.to_host(ctx)[7]
    var orig_l = lstm.params.w_hh.to_host(ctx)
    var pl = orig_l.copy(); pl[7] += eps
    var mnl = orig_l.copy(); mnl[7] -= eps
    var tpl = GpuTensor.from_host(ctx, pl, 4 * cfg.hidden_size, cfg.hidden_size)
    ctx.enqueue_copy(lstm.params.w_hh.device_buffer, tpl.device_buffer); ctx.synchronize()
    var lpl = lstm.forward(ctx, idx, targets)
    var tml = GpuTensor.from_host(ctx, mnl, 4 * cfg.hidden_size, cfg.hidden_size)
    ctx.enqueue_copy(lstm.params.w_hh.device_buffer, tml.device_buffer); ctx.synchronize()
    var lml = lstm.forward(ctx, idx, targets)
    var tol_t = GpuTensor.from_host(ctx, orig_l, 4 * cfg.hidden_size, cfg.hidden_size)
    ctx.enqueue_copy(lstm.params.w_hh.device_buffer, tol_t.device_buffer); ctx.synchronize()
    if abs((lpl - lml) / (Float32(2.0) * eps) - g_lwhh) >= 2e-2:
        raise Error("LSTM w_hh finite-diff mismatch")

    var tc_lstm = TrainConfig(batch_size=B, max_iters=80, learning_rate=3e-2, min_lr=3e-2, warmup_iters=0, lr_decay_iters=80, weight_decay=0.0)
    var l_lstm = Float32(0.0)
    for step in range(1, 81):
        lstm.zero_grad(ctx)
        l_lstm = lstm.forward(ctx, idx, targets)
        lstm.backward(ctx)
        step_lstm_adamw(ctx, lstm, get_lr(step, tc_lstm), tc_lstm, step)
    if l_lstm >= 0.15:
        raise Error("LSTM failed to overfit: " + String(l_lstm))


def test_resnet(ctx: DeviceContext) raises:
    var cfg = ResNetConfig(img_size=8, in_chans=3, num_classes=4, n_blocks=2, channels=16)
    var B = 2
    var rn = ResNet.create(ctx, cfg, B)
    rn.init_weights(ctx, 42)

    var imgs = List[Float32]()
    for i in range(B * 8 * 8 * 3):
        imgs.append(Float32((i % 11) - 5) * 0.1)
    var labels = List[Int32]()
    labels.append(0); labels.append(2)

    rn.zero_grad(ctx)
    var _ = rn.forward(ctx, imgs, labels)
    rn.backward(ctx)

    var g = rn.grads.blocks[0].conv1_w.to_host(ctx)[5]
    var orig = rn.params.blocks[0].conv1_w.to_host(ctx)
    var eps = Float32(1e-3)
    var p = orig.copy(); p[5] += eps
    var mn = orig.copy(); mn[5] -= eps
    var tp = GpuTensor.from_host(ctx, p, rn.params.blocks[0].conv1_w.d0, rn.params.blocks[0].conv1_w.d1)
    ctx.enqueue_copy(rn.params.blocks[0].conv1_w.device_buffer, tp.device_buffer); ctx.synchronize()
    var lp = rn.forward(ctx, imgs, labels)
    var tm = GpuTensor.from_host(ctx, mn, rn.params.blocks[0].conv1_w.d0, rn.params.blocks[0].conv1_w.d1)
    ctx.enqueue_copy(rn.params.blocks[0].conv1_w.device_buffer, tm.device_buffer); ctx.synchronize()
    var lm = rn.forward(ctx, imgs, labels)
    var to = GpuTensor.from_host(ctx, orig, rn.params.blocks[0].conv1_w.d0, rn.params.blocks[0].conv1_w.d1)
    ctx.enqueue_copy(rn.params.blocks[0].conv1_w.device_buffer, to.device_buffer); ctx.synchronize()
    if abs((lp - lm) / (Float32(2.0) * eps) - g) >= 2e-2:
        raise Error("ResNet conv1_w finite-diff mismatch")

    var tc = TrainConfig(batch_size=B, max_iters=80, learning_rate=1e-2, min_lr=1e-2, warmup_iters=0, lr_decay_iters=80, weight_decay=0.0)
    var l_rn = Float32(0.0)
    for step in range(1, 81):
        rn.zero_grad(ctx)
        l_rn = rn.forward(ctx, imgs, labels)
        rn.backward(ctx)
        step_resnet_adamw(ctx, rn, get_lr(step, tc), tc, step)
    if l_rn >= 0.1:
        raise Error("ResNet failed to overfit: " + String(l_rn))


def test_dit(ctx: DeviceContext) raises:
    var cfg = DiTConfig(img_size=8, patch_size=4, in_chans=3, num_classes=4, n_layer=2, n_head=2, n_embd=16)
    var B = 2
    var dit = DiT.create(ctx, cfg, B)
    dit.init_weights(ctx, 42)

    var x_t = List[Float32]()
    var eps_tgt = List[Float32]()
    for i in range(B * 8 * 8 * 3):
        x_t.append(Float32((i % 11) - 5) * 0.1)
        eps_tgt.append(Float32((i % 7) - 3) * 0.1)
    var t_steps = List[Int32]()
    t_steps.append(10); t_steps.append(25)
    var y_cls = List[Int32]()
    y_cls.append(1); y_cls.append(3)

    dit.zero_grad(ctx)
    var _ = dit.forward(ctx, x_t, t_steps, y_cls, eps_tgt)
    dit.backward(ctx)

    var g = dit.grads.blocks[0].ada_w.to_host(ctx)[5]
    var orig = dit.params.blocks[0].ada_w.to_host(ctx)
    var eps = Float32(1e-3)
    var p = orig.copy(); p[5] += eps
    var mn = orig.copy(); mn[5] -= eps
    var tp = GpuTensor.from_host(ctx, p, dit.params.blocks[0].ada_w.d0, dit.params.blocks[0].ada_w.d1)
    ctx.enqueue_copy(dit.params.blocks[0].ada_w.device_buffer, tp.device_buffer); ctx.synchronize()
    var lp = dit.forward(ctx, x_t, t_steps, y_cls, eps_tgt)
    var tm = GpuTensor.from_host(ctx, mn, dit.params.blocks[0].ada_w.d0, dit.params.blocks[0].ada_w.d1)
    ctx.enqueue_copy(dit.params.blocks[0].ada_w.device_buffer, tm.device_buffer); ctx.synchronize()
    var lm = dit.forward(ctx, x_t, t_steps, y_cls, eps_tgt)
    var to = GpuTensor.from_host(ctx, orig, dit.params.blocks[0].ada_w.d0, dit.params.blocks[0].ada_w.d1)
    ctx.enqueue_copy(dit.params.blocks[0].ada_w.device_buffer, to.device_buffer); ctx.synchronize()
    if abs((lp - lm) / (Float32(2.0) * eps) - g) >= 2e-2:
        raise Error("DiT ada_w finite-diff mismatch")

    var tc = TrainConfig(batch_size=B, max_iters=80, learning_rate=1e-2, min_lr=1e-2, warmup_iters=0, lr_decay_iters=80, weight_decay=0.0)
    var l_dit = Float32(0.0)
    for step in range(1, 81):
        dit.zero_grad(ctx)
        l_dit = dit.forward(ctx, x_t, t_steps, y_cls, eps_tgt)
        dit.backward(ctx)
        step_dit_adamw(ctx, dit, get_lr(step, tc), tc, step)
    if l_dit >= 0.02:
        raise Error("DiT failed to overfit MSE: " + String(l_dit))


def test_moe(ctx: DeviceContext) raises:
    var cfg = MoEConfig(
        vocab_size=16, block_size=8, n_layer=2, n_head=2, n_embd=16,
        n_experts=4, top_k=2, aux_loss_coeff=0.01,
    )
    var B = 2
    var m = MoELM.create(ctx, cfg, B)
    m.init_weights(ctx, 42)

    var tokens = List[Int32]()
    var targets = List[Int32]()
    for b in range(B):
        for t in range(cfg.block_size):
            tokens.append(Int32((b * 3 + t) % cfg.vocab_size))
            targets.append(Int32((b * 3 + t + 1) % cfg.vocab_size))

    # Finite-difference check on router gate_w[0]
    var base_loss = m.forward_loss(ctx, tokens, targets)
    m.backward(ctx, tokens)
    ctx.synchronize()
    var grad_gate = m.blocks[0].d_gate_w.to_host(ctx)
    var eps = Float32(1e-3)
    var max_err = Float32(0.0)
    var gate_host = m.blocks[0].gate_w.to_host(ctx)
    for idx in range(4):
        var orig = gate_host[idx]
        gate_host[idx] = orig + eps
        ctx.enqueue_copy(m.blocks[0].gate_w.device_buffer, gate_host.unsafe_ptr())
        var lp = m.forward_loss(ctx, tokens, targets)
        gate_host[idx] = orig - eps
        ctx.enqueue_copy(m.blocks[0].gate_w.device_buffer, gate_host.unsafe_ptr())
        var lm = m.forward_loss(ctx, tokens, targets)
        gate_host[idx] = orig
        ctx.enqueue_copy(m.blocks[0].gate_w.device_buffer, gate_host.unsafe_ptr())
        var fd = (lp - lm) / (Float32(2.0) * eps)
        var err = abs(fd - grad_gate[idx])
        if err > max_err:
            max_err = err
    print("  [MoE] router gate grad max_err =", max_err)
    if max_err > 5e-2:
        raise Error("MoE router gate gradient mismatch!")

    # Overfit test
    var tcfg = TrainConfig(
        learning_rate=3e-3, min_lr=3e-3, warmup_iters=0, max_iters=60,
        weight_decay=0.0, beta1=0.9, beta2=0.999,
    )
    var first_loss = Float32(0.0)
    var last_loss = Float32(0.0)
    for step in range(60):
        var loss = m.forward_loss(ctx, tokens, targets)
        if step == 0:
            first_loss = loss
        last_loss = loss
        m.backward(ctx, tokens)
        var lr = get_lr(step + 1, tcfg)
        step_moe_adamw(ctx, m, lr, tcfg.beta1, tcfg.beta2, Float32(1e-8), tcfg.weight_decay, step + 1)
    print("  [MoE] step 0 loss =", first_loss, "step 59 loss =", last_loss)
    if not (last_loss < first_loss * 0.35):
        raise Error("MoE failed to overfit!")


def test_mamba(ctx: DeviceContext) raises:
    var cfg = MambaConfig(
        vocab_size=16, block_size=8, n_layer=2, n_embd=16,
        d_state=8, d_conv=4, expand=2,
    )
    var B = 2
    var m = MambaLM.create(ctx, cfg, B)
    m.init_weights(ctx, 42)

    var tokens = List[Int32]()
    var targets = List[Int32]()
    for b in range(B):
        for t in range(cfg.block_size):
            tokens.append(Int32((b * 3 + t) % cfg.vocab_size))
            targets.append(Int32((b * 3 + t + 1) % cfg.vocab_size))

    # Finite-difference check on A_log[0..3]
    var base_loss = m.forward_loss(ctx, tokens, targets)
    m.backward(ctx, tokens)
    ctx.synchronize()
    var grad_A = m.blocks[0].d_A_log.to_host(ctx)
    var eps = Float32(1e-3)
    var max_err = Float32(0.0)
    var A_host = m.blocks[0].A_log.to_host(ctx)
    for idx in range(4):
        var orig = A_host[idx]
        A_host[idx] = orig + eps
        ctx.enqueue_copy(m.blocks[0].A_log.device_buffer, A_host.unsafe_ptr())
        var lp = m.forward_loss(ctx, tokens, targets)
        A_host[idx] = orig - eps
        ctx.enqueue_copy(m.blocks[0].A_log.device_buffer, A_host.unsafe_ptr())
        var lm = m.forward_loss(ctx, tokens, targets)
        A_host[idx] = orig
        ctx.enqueue_copy(m.blocks[0].A_log.device_buffer, A_host.unsafe_ptr())
        var fd = (lp - lm) / (Float32(2.0) * eps)
        var err = abs(fd - grad_A[idx])
        if err > max_err:
            max_err = err
    print("  [Mamba] A_log grad max_err =", max_err)
    if max_err > 5e-2:
        raise Error("Mamba A_log gradient mismatch!")

    # Overfit test
    var tcfg = TrainConfig(
        learning_rate=3e-3, min_lr=3e-3, warmup_iters=0, max_iters=60,
        weight_decay=0.0, beta1=0.9, beta2=0.999,
    )
    var first_loss = Float32(0.0)
    var last_loss = Float32(0.0)
    for step in range(60):
        var loss = m.forward_loss(ctx, tokens, targets)
        if step == 0:
            first_loss = loss
        last_loss = loss
        m.backward(ctx, tokens)
        var lr = get_lr(step + 1, tcfg)
        step_mamba_adamw(ctx, m, lr, tcfg.beta1, tcfg.beta2, Float32(1e-8), tcfg.weight_decay, step + 1)
    print("  [Mamba] step 0 loss =", first_loss, "step 59 loss =", last_loss)
    if not (last_loss < first_loss * 0.35):
        raise Error("Mamba failed to overfit!")


def main() raises:
    var ctx = DeviceContext()
    test_mlp_mixer(ctx)
    test_rnn_and_lstm(ctx)
    test_resnet(ctx)
    test_dit(ctx)
    test_moe(ctx)
    test_mamba(ctx)
    print("test_architectures PASSED!")
