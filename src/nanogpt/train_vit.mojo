"""Unified Vision training & evaluation CLI (ViT, MLP-Mixer, ResNet, DiT) on CIFAR-10."""

from std.math import sqrt
from max.gpu.host import DeviceContext
from nanogpt.config import ViTConfig, TrainConfig
from nanogpt.data import ImageDataset, _xorshift64
from nanogpt.vit import ViT, ViTAdamWState, step_vit_adamw
from nanogpt.architectures.mlp_mixer import MLPMixerConfig, MLPMixer, step_mixer_adamw
from nanogpt.architectures.resnet import ResNetConfig, ResNet, step_resnet_adamw
from nanogpt.architectures.dit import DiTConfig, DiT, step_dit_adamw
from nanogpt.cli_args import (
    argv_to_list,
    has_help_flag,
    next_flag_value,
    parse_bool_flag,
    load_image_dataset,
    log_train_step,
)
from std.time import perf_counter_ns
from std.math import cos


def _vit_lr(step: Int, tc: TrainConfig) -> Float32:
    if step < tc.warmup_iters:
        return tc.learning_rate * Float32(step + 1) / Float32(tc.warmup_iters + 1)
    if step >= tc.lr_decay_iters or tc.lr_decay_iters <= tc.warmup_iters:
        return tc.min_lr
    var decay_ratio = Float32(step - tc.warmup_iters) / Float32(
        tc.lr_decay_iters - tc.warmup_iters
    )
    var coeff = Float32(0.5) * (
        Float32(1.0) + cos(Float32(3.141592653589793) * decay_ratio)
    )
    return tc.min_lr + coeff * (tc.learning_rate - tc.min_lr)


def _eval_vit(
    ctx: DeviceContext,
    mut vit: ViT,
    test_ds: ImageDataset,
    eval_batches: Int,
) raises -> Tuple[Float32, Float32]:
    """Evaluate mean loss and top-1 accuracy over `eval_batches` test batches."""
    var B = vit.batch_size
    var total_loss = Float32(0.0)
    var total_correct = 0
    var total_seen = 0
    var max_batches = min(eval_batches, test_ds.num_images() // B)
    for b in range(max_batches):
        var batch = test_ds.get_slice(b * B, B)
        var res = vit.forward_eval(ctx, batch[0], batch[1])
        total_loss += res[0]
        total_correct += res[1]
        total_seen += B
    return (
        total_loss / Float32(max_batches),
        Float32(total_correct) / Float32(total_seen),
    )


def make_ddpm_noisy_batch(
    x0: List[Float32],
    batch_size: Int,
    img_elems: Int,
    num_steps: Int,
    mut rng: UInt64,
) -> Tuple[List[Float32], List[Float32], List[Int32]]:
    """Apply linear DDPM forward diffusion `x_t = sqrt(a_bar) * x_0 + sqrt(1 - a_bar) * eps`."""
    var total = batch_size * img_elems
    var x_t = List[Float32](capacity=total)
    var eps = List[Float32](capacity=total)
    var timesteps = List[Int32](capacity=batch_size)
    var sqrt_ab = List[Float32](capacity=batch_size)
    var sqrt_one_m_ab = List[Float32](capacity=batch_size)
    for _ in range(batch_size):
        var t = Int(_xorshift64(rng) % UInt64(num_steps))
        timesteps.append(Int32(t))
        # Linear alpha_bar schedule from 0.999 (t=0) down to 0.05 (t=num_steps-1)
        var frac = Float32(t) / Float32(num_steps - 1 if num_steps > 1 else 1)
        var a_bar = Float32(0.999) - frac * Float32(0.949)
        sqrt_ab.append(sqrt(a_bar))
        sqrt_one_m_ab.append(sqrt(Float32(1.0) - a_bar))

    for b in range(batch_size):
        var sa = sqrt_ab[b]
        var sb = sqrt_one_m_ab[b]
        var base = b * img_elems
        for i in range(img_elems):
            # Box-Muller-free bounded CLT noise (sum of 3 uniforms ~ N(0, 1))
            var u1 = Float32(_xorshift64(rng) & 0xFFFF) / Float32(65535.0)
            var u2 = Float32(_xorshift64(rng) & 0xFFFF) / Float32(65535.0)
            var u3 = Float32(_xorshift64(rng) & 0xFFFF) / Float32(65535.0)
            var e = (u1 + u2 + u3 - Float32(1.5)) * Float32(2.0)
            eps.append(e)
            x_t.append(sa * x0[base + i] + sb * e)
    return (x_t^, eps^, timesteps^)


def print_train_vit_help():
    print(
        "Usage: train_vit [OPTIONS]\n\n"
        "Vision training options (CIFAR-10 32x32x3 RGB):\n"
        "  --arch NAME          vit | mixer | resnet | dit  (default: vit)\n"
        "  --data-dir DIR       Dataset directory           (default: data/cifar10)\n"
        "  --max-iters N        Training steps              (default: 500)\n"
        "  --batch-size N       Images per batch            (default: 32)\n"
        "  --n-layer N          Blocks / layers             (default: 4)\n"
        "  --n-head N           Attention heads (vit/dit)   (default: 4)\n"
        "  --n-embd N           Embedding / channel width   (default: 128)\n"
        "  --patch-size N       Patch size (vit/mixer/dit)  (default: 4)\n"
        "  --dropout F          Dropout prob (vit)          (default: 0.1)\n"
        "  --bias BOOL          Use bias in linear layers   (default: true)\n"
        "  --lr F               Peak learning rate          (default: 1e-3)\n"
        "  --eval-interval N    Eval frequency in steps     (default: 100)\n"
        "  --eval-batches N     Test batches per eval       (default: 25)\n"
        "  --predict N          Print N sample predictions  (default: 0, vit only)\n"
        "  -h, --help           Show this help message"
    )


def run_train_vit(args: List[String]) raises:
    if has_help_flag(args):
        print_train_vit_help()
        return

    var arch = String("vit")
    var data_dir = String("data/cifar10")
    var max_iters = 500
    var batch_size = 32
    var n_layer = 4
    var n_head = 4
    var n_embd = 128
    var patch_size = 4
    var dropout = Float32(0.1)
    var bias = True
    var lr = Float32(1e-3)
    var eval_interval = 100
    var eval_batches = 25
    var predict_n = 0

    var i = 0
    while i < len(args):
        var kv = next_flag_value(args, i, "train_vit")
        var flag = kv[0]
        var val = kv[1]
        if flag == "--arch":
            arch = val
        elif flag == "--data-dir":
            data_dir = val
        elif flag == "--max-iters":
            max_iters = atol(val)
        elif flag == "--batch-size":
            batch_size = atol(val)
        elif flag == "--n-layer":
            n_layer = atol(val)
        elif flag == "--n-head":
            n_head = atol(val)
        elif flag == "--n-embd":
            n_embd = atol(val)
        elif flag == "--patch-size":
            patch_size = atol(val)
        elif flag == "--dropout":
            dropout = Float32(atof(val))
        elif flag == "--bias":
            bias = parse_bool_flag(val, "--bias")
        elif flag == "--lr":
            lr = Float32(atof(val))
        elif flag == "--eval-interval":
            eval_interval = atol(val)
        elif flag == "--eval-batches":
            eval_batches = atol(val)
        elif flag == "--predict":
            predict_n = atol(val)
        else:
            raise Error("train_vit: unknown flag '" + flag + "' (use --help)")

    if max_iters <= 0 or batch_size <= 0 or eval_interval <= 0 or eval_batches <= 0:
        raise Error("train_vit: --max-iters, --batch-size, --eval-interval, and --eval-batches must be > 0")
    if arch != "vit" and arch != "mixer" and arch != "resnet" and arch != "dit":
        raise Error("train_vit: unsupported --arch '" + arch + "' (expected vit|mixer|resnet|dit)")

    var train_ds = load_image_dataset(data_dir, "train")
    var test_ds = load_image_dataset(data_dir, "test")

    var tc = TrainConfig(
        batch_size=batch_size,
        max_iters=max_iters,
        learning_rate=lr,
        min_lr=lr * Float32(0.1),
        warmup_iters=min(50, max_iters // 10),
        lr_decay_iters=max_iters,
        weight_decay=Float32(0.05) if arch == "vit" else Float32(0.0),
        eval_interval=eval_interval,
    )
    var ctx = DeviceContext()
    var rng = tc.seed

    if arch == "vit":
        var cfg = ViTConfig(
            img_size=32, patch_size=patch_size, in_chans=3, num_classes=10,
            n_layer=n_layer, n_head=n_head, n_embd=n_embd, dropout=dropout, bias=bias,
        )
        var vit = ViT.create(ctx, cfg, batch_size)
        vit.init_weights(ctx, tc.seed)
        var opt = ViTAdamWState.create(ctx, cfg)
        print("Training ViT on CIFAR-10 (Metal GPU): params=" + String(vit.num_parameters()) + " | seq_len=" + String(cfg.seq_len()))

        for step in range(1, max_iters + 1):
            var t0 = perf_counter_ns()
            vit.zero_grad(ctx)
            var batch = train_ds.get_batch(batch_size, rng)
            var loss = vit.forward(ctx, batch[0], batch[1], True, rng)
            vit.backward(ctx)
            var cur_lr = _vit_lr(step, tc)
            step_vit_adamw(ctx, vit, opt, cur_lr, tc, step)
            var dt_ms = Float64(perf_counter_ns() - t0) / 1e6
            if step == 1 or step % 20 == 0 or step == max_iters:
                log_train_step(step, max_iters, loss, cur_lr, dt_ms)
            if step % eval_interval == 0 or step == max_iters:
                var ev = _eval_vit(ctx, vit, test_ds, eval_batches)
                print("  [eval] step=" + String(step) + " test_loss=" + String(ev[0]) + " test_acc=" + String(ev[1] * 100.0) + "%")

        if predict_n > 0:
            var names: List[String] = [
                "airplane", "automobile", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck",
            ]
            var batch = test_ds.get_slice(0, batch_size)
            var pred_res = vit.predict_probs(ctx, batch[0])
            var show_n = min(predict_n, batch_size)
            print("\nSample CIFAR-10 test image predictions:")
            for idx in range(show_n):
                var p = pred_res[0][idx]
                var c = Int(pred_res[1][idx] * 100.0)
                var actual = Int(batch[1][idx])
                var mark = "OK" if p == actual else "MISS"
                print("  img[" + String(idx) + "]: pred=" + names[p] + " (" + String(c) + "%) | actual=" + names[actual] + " [" + mark + "]")

    elif arch == "mixer":
        var cfg = MLPMixerConfig(
            img_size=32, patch_size=patch_size, in_chans=3, num_classes=10,
            n_layer=n_layer, n_embd=n_embd, token_mlp_dim=max(16, n_embd // 2), channel_mlp_dim=n_embd * 2,
        )
        var m = MLPMixer.create(ctx, cfg, batch_size)
        m.init_weights(ctx, tc.seed)
        print("Training MLP-Mixer on CIFAR-10 (Metal GPU): layers=" + String(n_layer) + " | width=" + String(n_embd))
        for step in range(1, max_iters + 1):
            var t0 = perf_counter_ns()
            m.zero_grad(ctx)
            var batch = train_ds.get_batch(batch_size, rng)
            var loss = m.forward(ctx, batch[0], batch[1])
            m.backward(ctx)
            var cur_lr = _vit_lr(step, tc)
            step_mixer_adamw(ctx, m, cur_lr, tc, step)
            var dt_ms = Float64(perf_counter_ns() - t0) / 1e6
            if step == 1 or step % 20 == 0 or step == max_iters:
                log_train_step(step, max_iters, loss, cur_lr, dt_ms)

    elif arch == "resnet":
        var cfg = ResNetConfig(img_size=32, in_chans=3, num_classes=10, n_blocks=n_layer, channels=n_embd)
        var rn = ResNet.create(ctx, cfg, batch_size)
        rn.init_weights(ctx, tc.seed)
        print("Training ResNet on CIFAR-10 (Metal GPU): blocks=" + String(n_layer) + " | channels=" + String(n_embd))
        for step in range(1, max_iters + 1):
            var t0 = perf_counter_ns()
            rn.zero_grad(ctx)
            var batch = train_ds.get_batch(batch_size, rng)
            var loss = rn.forward(ctx, batch[0], batch[1])
            rn.backward(ctx)
            var cur_lr = _vit_lr(step, tc)
            step_resnet_adamw(ctx, rn, cur_lr, tc, step)
            var dt_ms = Float64(perf_counter_ns() - t0) / 1e6
            if step == 1 or step % 20 == 0 or step == max_iters:
                log_train_step(step, max_iters, loss, cur_lr, dt_ms)

    else:
        var cfg = DiTConfig(
            img_size=32, patch_size=patch_size, in_chans=3, num_classes=10,
            n_layer=n_layer, n_head=n_head, n_embd=n_embd,
        )
        var dit = DiT.create(ctx, cfg, batch_size)
        dit.init_weights(ctx, tc.seed)
        print("Training DiT on CIFAR-10 (Metal GPU, DDPM noise MSE): layers=" + String(n_layer) + " | width=" + String(n_embd))
        for step in range(1, max_iters + 1):
            var t0 = perf_counter_ns()
            var batch = train_ds.get_batch(batch_size, rng)
            var diff = make_ddpm_noisy_batch(batch[0], batch_size, 32 * 32 * 3, 100, rng)
            dit.zero_grad(ctx)
            var loss = dit.forward(ctx, diff[0], diff[2], batch[1], diff[1])
            dit.backward(ctx)
            var cur_lr = _vit_lr(step, tc)
            step_dit_adamw(ctx, dit, cur_lr, tc, step)
            var dt_ms = Float64(perf_counter_ns() - t0) / 1e6
            if step == 1 or step % 20 == 0 or step == max_iters:
                log_train_step(step, max_iters, loss, cur_lr, dt_ms, "mse_loss")


def main() raises:
    run_train_vit(argv_to_list())
