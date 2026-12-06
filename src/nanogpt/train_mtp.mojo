"""Multi-Token Prediction (MTP) + RoPE training CLI on Apple Silicon Metal GPU."""

from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.data import Dataset, CharTokenizer
from nanogpt.mtp import MTPModel, MTPAdamWState, step_mtp_adamw
from nanogpt.train import get_lr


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


def main() raises:
    var data_dir = String("data/shakespeare_char")
    var max_iters = 200
    var batch_size = 8
    var block_size = 64
    var n_layer = 3
    var n_head = 4
    var n_embd = 128
    var mtp_n = 4
    var lr = Float32(1e-3)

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
        i += 2

    var tok = CharTokenizer.load(data_dir + "/meta.json")
    var train_ds = Dataset.load(data_dir + "/train.bin")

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
        var cur_lr = get_lr(step, tc)
        step_mtp_adamw(ctx, mtp, opt, cur_lr, tc, step)
        var dt_ms = Float64(perf_counter_ns() - t0) / 1e6

        if step == 1 or step % 20 == 0:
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
