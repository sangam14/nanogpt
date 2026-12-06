"""Metal GPU training & throughput benchmark CLI (real datasets only, zero mock data)."""

from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, ViTConfig, TrainConfig
from nanogpt.data import Dataset, ImageDataset
from nanogpt.model import GPT, AdamWState
from nanogpt.vit import ViT, ViTAdamWState, step_vit_adamw
from nanogpt.train import step_adamw
from nanogpt.train_vit import make_ddpm_noisy_batch
from nanogpt.checkpoint import read_checkpoint_config, load_checkpoint_weights_into
from nanogpt.architectures.mlp_mixer import MLPMixerConfig, MLPMixer, step_mixer_adamw
from nanogpt.architectures.rnn_lstm import RNNConfig, RNNLM, step_rnn_adamw, LSTMLM, step_lstm_adamw
from nanogpt.architectures.resnet import ResNetConfig, ResNet, step_resnet_adamw
from nanogpt.architectures.dit import DiTConfig, DiT, step_dit_adamw
from nanogpt.architectures.moe import MoEConfig, MoELM, step_moe_adamw
from nanogpt.architectures.mamba import MambaConfig, MambaLM, step_mamba_adamw
from nanogpt.cli_args import (
    argv_to_list,
    has_help_flag,
    next_flag_value,
    parse_bool_flag,
    load_text_dataset,
    load_image_dataset,
)


def _report_lm(
    name: String,
    init_loss: Float32,
    final_loss: Float32,
    total_ns: Int,
    iters: Int,
    tokens_per_step: Int,
):
    var ms = Float64(total_ns) / 1e6 / Float64(iters)
    var tok_s = Float64(tokens_per_step) / (ms / 1000.0)
    print(
        "LM  | " + name
        + " | init_loss=" + String(init_loss)
        + " | final_loss=" + String(final_loss)
        + " | ms/step=" + String(ms)
        + " | tok/s=" + String(Int(tok_s))
    )


def _report_vis(
    name: String,
    init_loss: Float32,
    final_loss: Float32,
    total_ns: Int,
    iters: Int,
    batch_size: Int,
):
    var ms = Float64(total_ns) / 1e6 / Float64(iters)
    var img_s = Float64(batch_size) / (ms / 1000.0)
    print(
        "VIS | " + name
        + " | init_loss=" + String(init_loss)
        + " | final_loss=" + String(final_loss)
        + " | ms/step=" + String(ms)
        + " | img/s=" + String(Int(img_s))
    )


def _bench_gpt(
    ctx: DeviceContext,
    ds: Dataset,
    cfg: GPTConfig,
    B: Int,
    T: Int,
    iters: Int,
    lr: Float32,
    ckpt_path: String,
) raises:
    var warmup = 3
    var tc = TrainConfig(batch_size=B, max_iters=iters, learning_rate=lr, min_lr=lr, warmup_iters=0, weight_decay=0.0)
    var gpt = GPT.create(ctx, cfg, B, T)
    if ckpt_path != "":
        var _ = load_checkpoint_weights_into(ctx, ckpt_path, gpt)
    else:
        gpt.init_weights(ctx, 42)
    var opt = AdamWState.create(ctx, cfg)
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
        step_adamw(ctx, gpt, opt, tc.learning_rate, tc, step)
        ctx.synchronize()
        var dt = Int(perf_counter_ns() - t0)
        if step == 1:
            init_loss = loss
        if step > warmup:
            total_ns += dt
            final_loss = loss
    _report_lm("GPT          ", init_loss, final_loss, total_ns, iters, B * T)


def _bench_lm_arch(
    ctx: DeviceContext,
    arch: String,
    ds: Dataset,
    V: Int,
    B: Int,
    T: Int,
    C: Int,
    L: Int,
    n_head: Int,
    iters: Int,
) raises:
    var warmup = 3
    var tc = TrainConfig(batch_size=B, max_iters=iters, learning_rate=3e-3, min_lr=3e-3, warmup_iters=0, weight_decay=0.0)
    var rng = UInt64(1337)
    var init_loss = Float32(0.0)
    var final_loss = Float32(0.0)
    var total_ns: Int = 0

    if arch == "rnn":
        var m = RNNLM.create(ctx, RNNConfig(vocab_size=V, n_embd=C, hidden_size=C), B, T)
        m.init_weights(ctx, 42)
        for step in range(1, iters + warmup + 1):
            var batch = ds.get_batch(B, T, rng)
            var t0 = perf_counter_ns()
            m.zero_grad(ctx)
            var loss = m.forward(ctx, batch[0], batch[1])
            m.backward(ctx)
            step_rnn_adamw(ctx, m, tc.learning_rate, tc, step)
            ctx.synchronize()
            var dt = Int(perf_counter_ns() - t0)
            if step == 1:
                init_loss = loss
            if step > warmup:
                total_ns += dt
                final_loss = loss
        _report_lm("RNN          ", init_loss, final_loss, total_ns, iters, B * T)
    elif arch == "lstm":
        var m = LSTMLM.create(ctx, RNNConfig(vocab_size=V, n_embd=C, hidden_size=C), B, T)
        m.init_weights(ctx, 42)
        for step in range(1, iters + warmup + 1):
            var batch = ds.get_batch(B, T, rng)
            var t0 = perf_counter_ns()
            m.zero_grad(ctx)
            var loss = m.forward(ctx, batch[0], batch[1])
            m.backward(ctx)
            step_lstm_adamw(ctx, m, tc.learning_rate, tc, step)
            ctx.synchronize()
            var dt = Int(perf_counter_ns() - t0)
            if step == 1:
                init_loss = loss
            if step > warmup:
                total_ns += dt
                final_loss = loss
        _report_lm("LSTM         ", init_loss, final_loss, total_ns, iters, B * T)
    elif arch == "moe":
        var cfg = MoEConfig(vocab_size=V, block_size=T, n_layer=L, n_head=n_head, n_embd=C, n_experts=4, top_k=2, aux_loss_coeff=0.01)
        var m = MoELM.create(ctx, cfg, B)
        m.init_weights(ctx, 42)
        for step in range(1, iters + warmup + 1):
            var batch = ds.get_batch(B, T, rng)
            var t0 = perf_counter_ns()
            var loss = m.forward_loss(ctx, batch[0], batch[1])
            m.backward(ctx, batch[0])
            step_moe_adamw(ctx, m, tc.learning_rate, tc.beta1, tc.beta2, Float32(1e-8), tc.weight_decay, step)
            ctx.synchronize()
            var dt = Int(perf_counter_ns() - t0)
            if step == 1:
                init_loss = loss
            if step > warmup:
                total_ns += dt
                final_loss = loss
        _report_lm("MoE (E=4,K=2)", init_loss, final_loss, total_ns, iters, B * T)
    elif arch == "mamba":
        var cfg = MambaConfig(vocab_size=V, block_size=T, n_layer=L, n_embd=C, d_state=16, d_conv=4, expand=2)
        var m = MambaLM.create(ctx, cfg, B)
        m.init_weights(ctx, 42)
        for step in range(1, iters + warmup + 1):
            var batch = ds.get_batch(B, T, rng)
            var t0 = perf_counter_ns()
            var loss = m.forward_loss(ctx, batch[0], batch[1])
            m.backward(ctx, batch[0])
            step_mamba_adamw(ctx, m, tc.learning_rate, tc.beta1, tc.beta2, Float32(1e-8), tc.weight_decay, step)
            ctx.synchronize()
            var dt = Int(perf_counter_ns() - t0)
            if step == 1:
                init_loss = loss
            if step > warmup:
                total_ns += dt
                final_loss = loss
        _report_lm("Mamba (SSM)  ", init_loss, final_loss, total_ns, iters, B * T)


def _bench_vision_arch(
    ctx: DeviceContext,
    arch: String,
    ds: ImageDataset,
    B: Int,
    C: Int,
    L: Int,
    n_head: Int,
    iters: Int,
) raises:
    var warmup = 3
    var tc = TrainConfig(batch_size=B, max_iters=iters, learning_rate=1e-3, min_lr=1e-3, warmup_iters=0, weight_decay=0.0)
    var rng = UInt64(1337)
    var init_loss = Float32(0.0)
    var final_loss = Float32(0.0)
    var total_ns: Int = 0

    if arch == "vit":
        var cfg = ViTConfig(img_size=32, patch_size=4, in_chans=3, num_classes=10, n_layer=L, n_head=n_head, n_embd=C, dropout=0.0, bias=True)
        var vit = ViT.create(ctx, cfg, B)
        vit.init_weights(ctx, 42)
        var opt = ViTAdamWState.create(ctx, cfg)
        for step in range(1, iters + warmup + 1):
            var batch = ds.get_batch(B, rng)
            var t0 = perf_counter_ns()
            vit.zero_grad(ctx)
            var loss = vit.forward(ctx, batch[0], batch[1], True, rng)
            vit.backward(ctx)
            step_vit_adamw(ctx, vit, opt, tc.learning_rate, tc, step)
            ctx.synchronize()
            var dt = Int(perf_counter_ns() - t0)
            if step == 1:
                init_loss = loss
            if step > warmup:
                total_ns += dt
                final_loss = loss
        _report_vis("ViT      ", init_loss, final_loss, total_ns, iters, B)
    elif arch == "mixer":
        var cfg = MLPMixerConfig(img_size=32, patch_size=4, in_chans=3, num_classes=10, n_layer=L, n_embd=C, token_mlp_dim=max(16, C // 2), channel_mlp_dim=C * 2)
        var m = MLPMixer.create(ctx, cfg, B)
        m.init_weights(ctx, 42)
        for step in range(1, iters + warmup + 1):
            var batch = ds.get_batch(B, rng)
            var t0 = perf_counter_ns()
            m.zero_grad(ctx)
            var loss = m.forward(ctx, batch[0], batch[1])
            m.backward(ctx)
            step_mixer_adamw(ctx, m, tc.learning_rate, tc, step)
            ctx.synchronize()
            var dt = Int(perf_counter_ns() - t0)
            if step == 1:
                init_loss = loss
            if step > warmup:
                total_ns += dt
                final_loss = loss
        _report_vis("MLP-Mixer", init_loss, final_loss, total_ns, iters, B)
    elif arch == "resnet":
        var m = ResNet.create(ctx, ResNetConfig(img_size=32, in_chans=3, num_classes=10, n_blocks=L, channels=16), B)
        m.init_weights(ctx, 42)
        for step in range(1, iters + warmup + 1):
            var batch = ds.get_batch(B, rng)
            var t0 = perf_counter_ns()
            m.zero_grad(ctx)
            var loss = m.forward(ctx, batch[0], batch[1])
            m.backward(ctx)
            step_resnet_adamw(ctx, m, tc.learning_rate, tc, step)
            ctx.synchronize()
            var dt = Int(perf_counter_ns() - t0)
            if step == 1:
                init_loss = loss
            if step > warmup:
                total_ns += dt
                final_loss = loss
        _report_vis("ResNet   ", init_loss, final_loss, total_ns, iters, B)
    elif arch == "dit":
        var m = DiT.create(ctx, DiTConfig(img_size=32, patch_size=4, in_chans=3, num_classes=10, n_layer=L, n_head=n_head, n_embd=C), B)
        m.init_weights(ctx, 42)
        for step in range(1, iters + warmup + 1):
            var batch = ds.get_batch(B, rng)
            var diff = make_ddpm_noisy_batch(batch[0], B, 32 * 32 * 3, 100, rng)
            var t0 = perf_counter_ns()
            m.zero_grad(ctx)
            var loss = m.forward(ctx, diff[0], diff[2], batch[1], diff[1])
            m.backward(ctx)
            step_dit_adamw(ctx, m, tc.learning_rate, tc, step)
            ctx.synchronize()
            var dt = Int(perf_counter_ns() - t0)
            if step == 1:
                init_loss = loss
            if step > warmup:
                total_ns += dt
                final_loss = loss
        _report_vis("DiT (MSE)", init_loss, final_loss, total_ns, iters, B)


def print_bench_help():
    print(
        "Usage: bench [OPTIONS]\n\n"
        "Metal GPU throughput & loss benchmark on real datasets:\n"
        "  --arch NAME          all | gpt | moe | mamba | rnn | lstm | vit | mixer | resnet | dit  (default: gpt)\n"
        "  --data-dir DIR       Text dataset directory (train.bin)      (default: data/shakespeare_char)\n"
        "  --vision-dir DIR     CIFAR-10 dataset directory              (default: data/cifar10)\n"
        "  --ckpt PATH          Optional GPT checkpoint to benchmark\n"
        "  --iters N            Measured training steps (after 3 warmup)(default: 50)\n"
        "  --vocab-size N       Vocabulary size (LMs without ckpt)      (default: 65)\n"
        "  --batch-size N       Batch size                              (default: 8)\n"
        "  --block-size N       Sequence context length (LMs)           (default: 64)\n"
        "  --n-layer N          Number of blocks/layers                 (default: 2)\n"
        "  --n-head N           Attention heads                         (default: 4)\n"
        "  --n-embd N           Embedding/hidden width                  (default: 64)\n"
        "  --bias BOOL          Use bias in GPT layers                  (default: false)\n"
        "  -h, --help           Show this help message"
    )


def run_bench(args: List[String]) raises:
    if has_help_flag(args):
        print_bench_help()
        return

    var arch = String("gpt")
    var data_dir = String("data/shakespeare_char")
    var vision_dir = String("data/cifar10")
    var ckpt_path = String("")
    var iters = 50
    var vocab_size = 65
    var batch_size = 8
    var block_size = 64
    var n_layer = 2
    var n_head = 4
    var n_embd = 64
    var bias = False

    var i = 0
    while i < len(args):
        var kv = next_flag_value(args, i, "bench")
        var flag = kv[0]
        var val = kv[1]
        if flag == "--arch":
            arch = val
        elif flag == "--data-dir":
            data_dir = val
        elif flag == "--vision-dir":
            vision_dir = val
        elif flag == "--ckpt":
            ckpt_path = val
        elif flag == "--iters":
            iters = atol(val)
        elif flag == "--vocab-size":
            vocab_size = atol(val)
        elif flag == "--batch-size":
            batch_size = atol(val)
        elif flag == "--block-size":
            block_size = atol(val)
        elif flag == "--n-layer":
            n_layer = atol(val)
        elif flag == "--n-head":
            n_head = atol(val)
        elif flag == "--n-embd":
            n_embd = atol(val)
        elif flag == "--bias":
            bias = parse_bool_flag(val, "--bias")
        else:
            raise Error("bench: unknown flag '" + flag + "' (use --help)")

    if iters <= 0 or batch_size <= 0 or block_size <= 0:
        raise Error("bench: --iters, --batch-size, and --block-size must be > 0")

    var ctx = DeviceContext()

    if arch == "all":
        var lm_ds = load_text_dataset(data_dir, "train")
        var vis_ds = load_image_dataset(vision_dir, "train")
        print("=== Language Models (" + data_dir + ", B=" + String(batch_size) + ", T=" + String(block_size) + ", C=" + String(n_embd) + ", L=" + String(n_layer) + ", steps=" + String(iters) + ") ===")
        var gpt_cfg = GPTConfig(block_size=block_size, vocab_size=vocab_size, n_layer=n_layer, n_head=n_head, n_embd=n_embd, dropout=0.0, bias=bias)
        _bench_gpt(ctx, lm_ds, gpt_cfg, batch_size, block_size, iters, Float32(3e-3), ckpt_path)
        _bench_lm_arch(ctx, "rnn", lm_ds, vocab_size, batch_size, block_size, n_embd, n_layer, n_head, iters)
        _bench_lm_arch(ctx, "lstm", lm_ds, vocab_size, batch_size, block_size, n_embd, n_layer, n_head, iters)
        _bench_lm_arch(ctx, "moe", lm_ds, vocab_size, batch_size, block_size, n_embd, n_layer, n_head, iters)
        _bench_lm_arch(ctx, "mamba", lm_ds, vocab_size, batch_size, block_size, n_embd, n_layer, n_head, iters)

        var vis_b = max(batch_size, 16)
        print("=== Vision Models (" + vision_dir + ", B=" + String(vis_b) + ", steps=" + String(iters) + ") ===")
        _bench_vision_arch(ctx, "vit", vis_ds, vis_b, n_embd, n_layer, n_head, iters)
        _bench_vision_arch(ctx, "mixer", vis_ds, vis_b, n_embd, n_layer, n_head, iters)
        _bench_vision_arch(ctx, "resnet", vis_ds, vis_b, n_embd, n_layer, n_head, iters)
        _bench_vision_arch(ctx, "dit", vis_ds, vis_b, n_embd, n_layer, n_head, iters)
    elif arch == "gpt":
        var lm_ds = load_text_dataset(data_dir, "train")
        var cfg = read_checkpoint_config(ckpt_path) if ckpt_path != "" else GPTConfig(
            block_size=block_size, vocab_size=vocab_size, n_layer=n_layer,
            n_head=n_head, n_embd=n_embd, dropout=0.0, bias=bias,
        )
        _bench_gpt(ctx, lm_ds, cfg, batch_size, min(block_size, cfg.block_size), iters, Float32(3e-3), ckpt_path)
    elif arch == "rnn" or arch == "lstm" or arch == "moe" or arch == "mamba":
        var lm_ds = load_text_dataset(data_dir, "train")
        _bench_lm_arch(ctx, arch, lm_ds, vocab_size, batch_size, block_size, n_embd, n_layer, n_head, iters)
    elif arch == "vit" or arch == "mixer" or arch == "resnet" or arch == "dit":
        var vis_ds = load_image_dataset(vision_dir, "train")
        _bench_vision_arch(ctx, arch, vis_ds, batch_size, n_embd, n_layer, n_head, iters)
    else:
        raise Error("bench: unknown --arch '" + arch + "' (use --help)")


def main() raises:
    run_bench(argv_to_list())
