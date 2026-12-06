"""Multi-Token Prediction (MTP) + RoPE training CLI on Apple Silicon Metal GPU."""

from std.math import cos
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.data import Dataset
from nanogpt.mtp import MTPModel, MTPAdamWState, step_mtp_adamw
from nanogpt.cli_args import (
    argv_to_list,
    has_help_flag,
    next_flag_value,
    load_char_tokenizer,
    load_text_dataset,
)


def _mtp_lr(step: Int, tc: TrainConfig) -> Float32:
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


def _get_mtp_batch(
    ds: Dataset,
    batch_size: Int,
    block_size: Int,
    mtp_n: Int,
    mut rng_state: UInt64,
) raises -> Tuple[List[Int32], List[Int32]]:
    """Sample `(idx[B*T], targets_flat[B*T*mtp_n])` with `k = 1..mtp_n` future offsets."""
    var n = ds.num_tokens()
    if n <= block_size + mtp_n:
        raise Error("train_mtp: dataset too short for block_size + mtp_n")
    var max_start = n - block_size - mtp_n
    var BT = batch_size * block_size
    var idx = List[Int32](capacity=BT)
    var targets = List[Int32](capacity=BT * mtp_n)
    var starts = List[Int](capacity=batch_size)

    for _ in range(batch_size):
        rng_state ^= rng_state << 13
        rng_state ^= rng_state >> 7
        rng_state ^= rng_state << 17
        var s = Int(rng_state % UInt64(max_start))
        starts.append(s)
        for t in range(block_size):
            idx.append(ds.tokens[s + t])

    for k in range(mtp_n):
        for b in range(batch_size):
            var s = starts[b]
            for t in range(block_size):
                targets.append(ds.tokens[s + t + 1 + k])

    return (idx^, targets^)


def print_train_mtp_help():
    print(
        "Usage: train_mtp [OPTIONS]\n\n"
        "Multi-Token Prediction (MTP) + RoPE training options:\n"
        "  --data-dir DIR       Dataset directory          (default: data/shakespeare_char)\n"
        "  --max-iters N        Training steps             (default: 200)\n"
        "  --batch-size N       Sequences per batch        (default: 8)\n"
        "  --block-size N       Context window length      (default: 64)\n"
        "  --n-layer N          Transformer layers         (default: 3)\n"
        "  --n-head N           Attention heads            (default: 4)\n"
        "  --n-embd N           Embedding width            (default: 128)\n"
        "  --mtp-n N            Future prediction heads    (default: 4)\n"
        "  --lr F               Peak learning rate         (default: 1e-3)\n"
        "  -h, --help           Show this help message"
    )


def run_train_mtp(args: List[String]) raises:
    if has_help_flag(args):
        print_train_mtp_help()
        return

    var data_dir = String("data/shakespeare_char")
    var max_iters = 200
    var batch_size = 8
    var block_size = 64
    var n_layer = 3
    var n_head = 4
    var n_embd = 128
    var mtp_n = 4
    var lr = Float32(1e-3)

    var i = 0
    while i < len(args):
        var kv = next_flag_value(args, i, "train_mtp")
        var flag = kv[0]
        var val = kv[1]
        if flag == "--arch":
            if val != "mtp":
                raise Error("train_mtp: expected --arch mtp, got '" + val + "'")
        elif flag == "--data-dir":
            data_dir = val
        elif flag == "--max-iters":
            max_iters = atol(val)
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
        elif flag == "--mtp-n":
            mtp_n = atol(val)
        elif flag == "--lr":
            lr = Float32(atof(val))
        else:
            raise Error("train_mtp: unknown flag '" + flag + "' (use --help)")

    if max_iters <= 0 or batch_size <= 0 or block_size <= 0 or mtp_n <= 0:
        raise Error("train_mtp: --max-iters, --batch-size, --block-size, and --mtp-n must be > 0")

    var tok = load_char_tokenizer(data_dir)
    var train_ds = load_text_dataset(data_dir, "train")

    var cfg = GPTConfig(
        block_size=block_size,
        vocab_size=tok.vocab_size(),
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=0.1,
        bias=False,
        use_rope=True,
        mtp_n=mtp_n,
    )
    var tc = TrainConfig(
        batch_size=batch_size,
        max_iters=max_iters,
        learning_rate=lr,
        min_lr=lr * Float32(0.1),
        warmup_iters=min(50, max_iters // 10),
        lr_decay_iters=max_iters,
    )

    var ctx = DeviceContext()
    var mtp = MTPModel.create(ctx, cfg, batch_size, block_size)
    mtp.init_weights(ctx, tc.seed)
    var opt = MTPAdamWState.create(ctx, cfg)

    print("Training MTP-GPT (RoPE + mtp_n=" + String(mtp_n) + ") on Metal GPU")
    var rng = tc.seed
    for step in range(1, max_iters + 1):
        var t0 = perf_counter_ns()
        var batch = _get_mtp_batch(train_ds, batch_size, block_size, mtp_n, rng)
        mtp.zero_grad(ctx)
        var loss = mtp.forward_mtp(ctx, batch[0], batch[1], True, rng)
        mtp.backward_mtp(ctx)
        var cur_lr = _mtp_lr(step, tc)
        step_mtp_adamw(ctx, mtp, opt, cur_lr, tc, step)
        var dt_ms = Float64(perf_counter_ns() - t0) / 1e6

        if step == 1 or step % 20 == 0 or step == max_iters:
            print(
                "step "
                + String(step)
                + "/"
                + String(max_iters)
                + " | mtp_loss="
                + String(loss)
                + " | "
                + String(Int(dt_ms))
                + " ms"
            )


def main() raises:
    run_train_mtp(argv_to_list())
