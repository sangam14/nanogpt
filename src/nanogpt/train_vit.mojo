"""Training & evaluation CLI for Vision Transformer (ViT) on CIFAR-10 (Metal GPU)."""

from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import ViTConfig, TrainConfig
from nanogpt.data import ImageDataset
from nanogpt.vit import ViT, ViTAdamWState, step_vit_adamw
from nanogpt.train import get_lr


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


def main() raises:
    var data_dir = String("data/cifar10")
    var max_iters = 500
    var batch_size = 32
    var n_layer = 4
    var n_head = 4
    var n_embd = 128
    var patch_size = 4
    var dropout = Float32(0.1)
    var lr = Float32(1e-3)
    var eval_interval = 100
    var eval_batches = 25
    var predict_n = 0

    var args = argv()
    var i = 1
    while i + 1 < len(args):
        var flag = String(args[i])
        var val = String(args[i + 1])
        if flag == "--data-dir":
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
        elif flag == "--lr":
            lr = Float32(atof(val))
        elif flag == "--eval-interval":
            eval_interval = atol(val)
        elif flag == "--eval-batches":
            eval_batches = atol(val)
        elif flag == "--predict":
            predict_n = atol(val)
        i += 2

    if max_iters <= 0 or batch_size <= 0 or eval_interval <= 0:
        raise Error("train_vit: --max-iters, --batch-size, and --eval-interval must be > 0")

    var train_ds = ImageDataset.load(
        data_dir + "/train_images.bin",
        data_dir + "/train_labels.bin",
        32,
        3,
    )
    var test_ds = ImageDataset.load(
        data_dir + "/test_images.bin",
        data_dir + "/test_labels.bin",
        32,
        3,
    )

    var cfg = ViTConfig(
        img_size=32,
        patch_size=patch_size,
        in_chans=3,
        num_classes=10,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        bias=True,
    )
    var tc = TrainConfig(
        batch_size=batch_size,
        max_iters=max_iters,
        learning_rate=lr,
        min_lr=lr * Float32(0.1),
        warmup_iters=min(50, max_iters // 10),
        lr_decay_iters=max_iters,
        weight_decay=0.05,
        eval_interval=eval_interval,
    )

    var ctx = DeviceContext()
    var vit = ViT.create(ctx, cfg, batch_size)
    vit.init_weights(ctx, tc.seed)
    var opt = ViTAdamWState.create(ctx, cfg)

    print(
        "Training ViT on CIFAR-10 (Metal GPU): params="
        + String(vit.num_parameters())
        + " | seq_len="
        + String(cfg.seq_len())
    )
    var rng = tc.seed

    for step in range(1, max_iters + 1):
        var t0 = perf_counter_ns()
        vit.zero_grad(ctx)
        var batch = train_ds.get_batch(batch_size, rng)
        var loss = vit.forward(ctx, batch[0], batch[1], True, rng)
        vit.backward(ctx)
        var cur_lr = get_lr(step, tc)
        step_vit_adamw(ctx, vit, opt, cur_lr, tc, step)
        var dt_ms = Float64(perf_counter_ns() - t0) / 1e6

        if step == 1 or step % 20 == 0:
            print(
                "step "
                + String(step)
                + "/"
                + String(max_iters)
                + " | loss="
                + String(loss)
                + " | lr="
                + String(cur_lr)
                + " | "
                + String(Int(dt_ms))
                + " ms"
            )

        if step % eval_interval == 0 or step == max_iters:
            var ev = _eval_vit(ctx, vit, test_ds, eval_batches)
            print(
                "  [eval] step="
                + String(step)
                + " test_loss="
                + String(ev[0])
                + " test_acc="
                + String(ev[1] * 100.0)
                + "%"
            )

    if predict_n > 0:
        var names = List[String]()
        names.append("airplane")
        names.append("automobile")
        names.append("bird")
        names.append("cat")
        names.append("deer")
        names.append("dog")
        names.append("frog")
        names.append("horse")
        names.append("ship")
        names.append("truck")

        var batch = test_ds.get_slice(0, batch_size)
        var pred_res = vit.predict_probs(ctx, batch[0])
        var show_n = min(predict_n, batch_size)
        print("\nSample CIFAR-10 test image predictions:")
        for idx in range(show_n):
            var p = pred_res[0][idx]
            var c = Int(pred_res[1][idx] * 100.0)
            var actual = Int(batch[1][idx])
            var mark = "OK" if p == actual else "MISS"
            print(
                "  img["
                + String(idx)
                + "]: pred="
                + names[p]
                + " ("
                + String(c)
                + "%) | actual="
                + names[actual]
                + " ["
                + mark
                + "]"
            )
