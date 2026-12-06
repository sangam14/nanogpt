"""Benchmark CLI for measuring Metal GPU forward+backward throughput."""

from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.model import GPT
from nanogpt.train import AdamWState, step_adamw


def main() raises:
    var batch_size = 8
    var block_size = 128
    var n_layer = 4
    var n_head = 4
    var n_embd = 128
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
        elif flag == "--n-layer":
            n_layer = atol(val)
        elif flag == "--n-head":
            n_head = atol(val)
        elif flag == "--n-embd":
            n_embd = atol(val)
        elif flag == "--iters":
            iters = atol(val)
        i += 2

    var cfg = GPTConfig(
        block_size=block_size,
        vocab_size=65,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=0.0,
        bias=False,
    )
    var tc = TrainConfig(batch_size=batch_size, max_iters=iters)

    var ctx = DeviceContext()
    var gpt = GPT.create(ctx, cfg, batch_size, block_size)
    gpt.init_weights(ctx, 42)
    var opt = AdamWState.create(ctx, cfg)

    var idx = List[Int32]()
    var targets = List[Int32]()
    for k in range(batch_size * block_size):
        idx.append(Int32(k % 65))
        targets.append(Int32((k + 1) % 65))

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
