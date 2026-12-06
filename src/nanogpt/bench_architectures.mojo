"""Unified training & throughput benchmark across all LM and Vision architectures on Metal GPU.

Benchmarks:
  Language Models (TinyShakespeare, B=8, T=64, C=64, L=2, 100 steps):
    1. GPT (Transformer)
    2. RNN (Elman)
    3. LSTM
    4. MoE (4 experts, top-2)
    5. Mamba (Selective SSM, d_state=16, d_conv=4, expand=2)

  Vision Models (CIFAR-10 32x32x3, B=16, 100 steps):
    6. ViT (patch=4, C=64, L=2, H=4)
    7. MLP-Mixer (patch=4, C=64, L=2)
    8. ResNet (channels=16, n_blocks=2)
    9. DiT (Diffusion Transformer, patch=4, C=64, L=2, H=4, MSE noise loss)
"""

from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, ViTConfig, TrainConfig
from nanogpt.data import Dataset, ImageDataset, _xorshift64
from nanogpt.model import GPT, AdamWState
from nanogpt.vit import ViT, ViTAdamWState, step_vit_adamw
from nanogpt.train import step_adamw
from nanogpt.architectures.mlp_mixer import MLPMixerConfig, MLPMixer, step_mixer_adamw
from nanogpt.architectures.rnn_lstm import RNNConfig, RNNLM, step_rnn_adamw, LSTMLM, step_lstm_adamw
from nanogpt.architectures.resnet import ResNetConfig, ResNet, step_resnet_adamw
from nanogpt.architectures.dit import DiTConfig, DiT, step_dit_adamw
from nanogpt.architectures.moe import MoEConfig, MoELM, step_moe_adamw
from nanogpt.architectures.mamba import MambaConfig, MambaLM, step_mamba_adamw


def _make_dit_noise_and_t(
    B: Int, img_elems: Int, mut rng: UInt64
) -> Tuple[List[Float32], List[Int32]]:
    var noise = List[Float32](capacity=B * img_elems)
    for _ in range(B * img_elems):
        var r = Float32(Int(_xorshift64(rng) % 2001) - 1000) / Float32(1000.0)
        noise.append(r)
    var timesteps = List[Int32](capacity=B)
    for _ in range(B):
        timesteps.append(Int32(_xorshift64(rng) % 100))
    return (noise^, timesteps^)


def bench_lms(ctx: DeviceContext, ds: Dataset, iters: Int) raises:
    var B = 8
    var T = 64
    var C = 64
    var L = 2
    var V = 65
    var warmup = 3
    var tc = TrainConfig(
        batch_size=B, max_iters=iters,
        learning_rate=3e-3, min_lr=3e-3, warmup_iters=0,
        weight_decay=0.0, beta1=0.9, beta2=0.999,
    )

    print("=== Language Models (TinyShakespeare, B=8, T=64, C=64, L=2, steps=" + String(iters) + ") ===")

    # 1. GPT (Transformer)
    var gpt_cfg = GPTConfig(vocab_size=V, block_size=T, n_layer=L, n_head=4, n_embd=C, dropout=0.0, bias=True)
    var gpt = GPT.create(ctx, gpt_cfg, B, T)
    gpt.init_weights(ctx, tc.seed)
    var gpt_opt = AdamWState.create(ctx, gpt_cfg)
    var rng = UInt64(1337)
    var init_loss = Float32(0.0)
    var final_loss = Float32(0.0)
    var total_ns: Int = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, T, rng)
        var t0 = perf_counter_ns()
        gpt.zero_grad(ctx)
        var loss = gpt.forward(ctx, batch[0], batch[1], True, rng)
        gpt.backward(ctx)
        step_adamw(ctx, gpt, gpt_opt, tc.learning_rate, tc, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    var ms = Float64(total_ns) / 1e6 / Float64(iters)
    var tok_s = Float64(B * T) / (ms / 1000.0)
    print("LM | GPT           | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | tok/s=" + String(tok_s))

    # 2. RNN
    var rnn_cfg = RNNConfig(vocab_size=V, n_embd=C, hidden_size=C)
    var rnn = RNNLM.create(ctx, rnn_cfg, B, T)
    rnn.init_weights(ctx, 42)
    rng = UInt64(1337)
    total_ns = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, T, rng)
        var t0 = perf_counter_ns()
        rnn.zero_grad(ctx)
        var loss = rnn.forward(ctx, batch[0], batch[1])
        rnn.backward(ctx)
        step_rnn_adamw(ctx, rnn, tc.learning_rate, tc, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    ms = Float64(total_ns) / 1e6 / Float64(iters)
    tok_s = Float64(B * T) / (ms / 1000.0)
    print("LM | RNN           | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | tok/s=" + String(tok_s))

    # 3. LSTM
    var lstm = LSTMLM.create(ctx, rnn_cfg, B, T)
    lstm.init_weights(ctx, 42)
    rng = UInt64(1337)
    total_ns = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, T, rng)
        var t0 = perf_counter_ns()
        lstm.zero_grad(ctx)
        var loss = lstm.forward(ctx, batch[0], batch[1])
        lstm.backward(ctx)
        step_lstm_adamw(ctx, lstm, tc.learning_rate, tc, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    ms = Float64(total_ns) / 1e6 / Float64(iters)
    tok_s = Float64(B * T) / (ms / 1000.0)
    print("LM | LSTM          | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | tok/s=" + String(tok_s))

    # 4. MoE
    var moe_cfg = MoEConfig(vocab_size=V, block_size=T, n_layer=L, n_head=4, n_embd=C, n_experts=4, top_k=2, aux_loss_coeff=0.01)
    var moe = MoELM.create(ctx, moe_cfg, B)
    moe.init_weights(ctx, 42)
    rng = UInt64(1337)
    total_ns = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, T, rng)
        var t0 = perf_counter_ns()
        var loss = moe.forward_loss(ctx, batch[0], batch[1])
        moe.backward(ctx, batch[0])
        step_moe_adamw(ctx, moe, tc.learning_rate, tc.beta1, tc.beta2, Float32(1e-8), tc.weight_decay, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    ms = Float64(total_ns) / 1e6 / Float64(iters)
    tok_s = Float64(B * T) / (ms / 1000.0)
    print("LM | MoE (E=4,K=2) | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | tok/s=" + String(tok_s))

    # 5. Mamba
    var mamba_cfg = MambaConfig(vocab_size=V, block_size=T, n_layer=L, n_embd=C, d_state=16, d_conv=4, expand=2)
    var mamba = MambaLM.create(ctx, mamba_cfg, B)
    mamba.init_weights(ctx, 42)
    rng = UInt64(1337)
    total_ns = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, T, rng)
        var t0 = perf_counter_ns()
        var loss = mamba.forward_loss(ctx, batch[0], batch[1])
        mamba.backward(ctx, batch[0])
        step_mamba_adamw(ctx, mamba, tc.learning_rate, tc.beta1, tc.beta2, Float32(1e-8), tc.weight_decay, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    ms = Float64(total_ns) / 1e6 / Float64(iters)
    tok_s = Float64(B * T) / (ms / 1000.0)
    print("LM | Mamba (SSM)   | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | tok/s=" + String(tok_s))


def bench_vision(ctx: DeviceContext, ds: ImageDataset, iters: Int) raises:
    var B = 16
    var warmup = 3
    var tc = TrainConfig(
        batch_size=B, max_iters=iters,
        learning_rate=1e-3, min_lr=1e-3, warmup_iters=0,
        weight_decay=0.0, beta1=0.9, beta2=0.999,
    )

    print("=== Vision Models (CIFAR-10 32x32x3, B=16, steps=" + String(iters) + ") ===")

    # 6. ViT
    var vit_cfg = ViTConfig(img_size=32, patch_size=4, in_chans=3, num_classes=10, n_layer=2, n_head=4, n_embd=64, dropout=0.0, bias=True)
    var vit = ViT.create(ctx, vit_cfg, B)
    vit.init_weights(ctx, 42)
    var vit_opt = ViTAdamWState.create(ctx, vit_cfg)
    var rng = UInt64(1337)
    var init_loss = Float32(0.0)
    var final_loss = Float32(0.0)
    var total_ns: Int = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, rng)
        var t0 = perf_counter_ns()
        vit.zero_grad(ctx)
        var loss = vit.forward(ctx, batch[0], batch[1], True, rng)
        vit.backward(ctx)
        step_vit_adamw(ctx, vit, vit_opt, tc.learning_rate, tc, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    var ms = Float64(total_ns) / 1e6 / Float64(iters)
    var img_s = Float64(B) / (ms / 1000.0)
    print("VIS | ViT       | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | img/s=" + String(img_s))

    # 7. MLP-Mixer
    var mix_cfg = MLPMixerConfig(img_size=32, patch_size=4, in_chans=3, num_classes=10, n_layer=2, n_embd=64, token_mlp_dim=32, channel_mlp_dim=128)
    var mixer = MLPMixer.create(ctx, mix_cfg, B)
    mixer.init_weights(ctx, 42)
    rng = UInt64(1337)
    total_ns = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, rng)
        var t0 = perf_counter_ns()
        mixer.zero_grad(ctx)
        var loss = mixer.forward(ctx, batch[0], batch[1])
        mixer.backward(ctx)
        step_mixer_adamw(ctx, mixer, tc.learning_rate, tc, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    ms = Float64(total_ns) / 1e6 / Float64(iters)
    img_s = Float64(B) / (ms / 1000.0)
    print("VIS | MLP-Mixer | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | img/s=" + String(img_s))

    # 8. ResNet
    var res_cfg = ResNetConfig(img_size=32, in_chans=3, num_classes=10, n_blocks=2, channels=16)
    var resnet = ResNet.create(ctx, res_cfg, B)
    resnet.init_weights(ctx, 42)
    rng = UInt64(1337)
    total_ns = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, rng)
        var t0 = perf_counter_ns()
        resnet.zero_grad(ctx)
        var loss = resnet.forward(ctx, batch[0], batch[1])
        resnet.backward(ctx)
        step_resnet_adamw(ctx, resnet, tc.learning_rate, tc, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    ms = Float64(total_ns) / 1e6 / Float64(iters)
    img_s = Float64(B) / (ms / 1000.0)
    print("VIS | ResNet    | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | img/s=" + String(img_s))

    # 9. DiT (Diffusion Transformer - MSE noise prediction)
    var dit_cfg = DiTConfig(img_size=32, patch_size=4, in_chans=3, num_classes=10, n_layer=2, n_head=4, n_embd=64)
    var dit = DiT.create(ctx, dit_cfg, B)
    dit.init_weights(ctx, 42)
    rng = UInt64(1337)
    total_ns = 0
    for step in range(1, iters + warmup + 1):
        var batch = ds.get_batch(B, rng)
        var nt = _make_dit_noise_and_t(B, 32 * 32 * 3, rng)
        var t0 = perf_counter_ns()
        dit.zero_grad(ctx)
        var loss = dit.forward(ctx, batch[0], nt[1], batch[1], nt[0])
        dit.backward(ctx)
        step_dit_adamw(ctx, dit, tc.learning_rate, tc, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    ms = Float64(total_ns) / 1e6 / Float64(iters)
    img_s = Float64(B) / (ms / 1000.0)
    print("VIS | DiT (MSE) | init_loss=" + String(init_loss) + " | final_loss=" + String(final_loss) + " | ms/step=" + String(ms) + " | img/s=" + String(img_s))


def main() raises:
    var ctx = DeviceContext()
    var lm_ds = Dataset.load("data/shakespeare_char/train.bin")
    var vis_ds = ImageDataset.load("data/cifar10/train_images.bin", "data/cifar10/train_labels.bin", 32, 3)
    var iters = 100
    bench_lms(ctx, lm_ds, iters)
    bench_vision(ctx, vis_ds, iters)
    print("bench_architectures DONE!")
