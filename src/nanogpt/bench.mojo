"""Benchmark CLI for measuring Metal GPU forward+backward throughput."""

from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.model import GPT, AdamWState
from nanogpt.train import step_adamw
from nanogpt.checkpoint import read_checkpoint_config, load_checkpoint_weights_into


def main() raises:
    var batch_size = 8
    var block_size = 128
    var vocab_size = 65
    var n_layer = 4
    var n_head = 4
    var n_embd = 128
    var bias = False
    var ckpt_path = String("")
    var iters = 10

    var args = argv()
    var i = 1
    while i + 1 < len(args):
        var flag = String(args[i])
        var val = String(args[i + 1])
        if flag == "--batch-size":
            batch_size = atol(val)
        elif flag == "--block-size":
            block_size = atol(val)
        elif flag == "--vocab-size":
            vocab_size = atol(val)
        elif flag == "--n-layer":
            n_layer = atol(val)
        elif flag == "--n-head":
            n_head = atol(val)
        elif flag == "--n-embd":
            n_embd = atol(val)
        elif flag == "--bias":
            bias = (val == "1" or val == "true")
        elif flag == "--ckpt":
            ckpt_path = val
        elif flag == "--iters":
            iters = atol(val)
        i += 2

    if iters <= 0 or batch_size <= 0 or block_size <= 0:
        raise Error("bench: --iters, --batch-size, and --block-size must be > 0")

    var ctx = DeviceContext()
    var cfg = read_checkpoint_config(ckpt_path) if ckpt_path != "" else GPTConfig(
        block_size=block_size,
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=0.0,
        bias=bias,
    )
    var gpt = GPT.create(ctx, cfg, batch_size, min(block_size, cfg.block_size))
    if ckpt_path != "":
        var _ = load_checkpoint_weights_into(ctx, ckpt_path, gpt)
    else:
        gpt.init_weights(ctx, 42)
    var tc = TrainConfig(batch_size=batch_size, max_iters=iters)
    var opt = AdamWState.create(ctx, cfg)

    var idx = List[Int32]()
    var targets = List[Int32]()
    for k in range(batch_size * gpt.max_seq_len):
        idx.append(Int32(k % cfg.vocab_size))
        targets.append(Int32((k + 1) % cfg.vocab_size))

    # Warmup
    for w in range(1, 3):
        gpt.zero_grad(ctx)
        var _ = gpt.forward(ctx, idx, targets, True, UInt64(w))
        gpt.backward(ctx)
        step_adamw(ctx, gpt, opt, tc.learning_rate, tc, w)

    var t0 = perf_counter_ns()
    for step in range(3, iters + 3):
        gpt.zero_grad(ctx)
        var _ = gpt.forward(ctx, idx, targets, True, UInt64(step))
        gpt.backward(ctx)
        step_adamw(ctx, gpt, opt, tc.learning_rate, tc, step)
    var elapsed_s = Float64(perf_counter_ns() - t0) / 1e9
    var ms_per_iter = (elapsed_s * 1000.0) / Float64(iters)
    var tok_per_sec = Float64(batch_size * block_size * iters) / elapsed_s
    print(
        "bench: params="
        + String(gpt.num_parameters())
        + " | "
        + String(ms_per_iter)
        + " ms/iter | "
        + String(Int(tok_per_sec))
        + " tok/s"
    )
