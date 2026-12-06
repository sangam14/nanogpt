from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.model import GPT
from nanogpt.train import AdamWState, step_adamw, get_lr
from nanogpt.sample import generate_tokens


def test_overfit_single_batch(ctx: DeviceContext) raises:
    var cfg = GPTConfig(
        block_size=8,
        vocab_size=12,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
    )
    var gpt = GPT.create(ctx, cfg, batch_size=2, seq_len=8)
    gpt.init_weights(ctx, 42)
    var opt = AdamWState.create(ctx, cfg)
    var tc = TrainConfig(
        batch_size=2,
        max_iters=50,
        learning_rate=1e-2,
        min_lr=1e-2,
        warmup_iters=0,
        lr_decay_iters=50,
        weight_decay=0.0,
        grad_clip=1.0,
    )

    var idx = List[Int32]()
    var targets = List[Int32]()
    for b in range(2):
        for t in range(8):
            idx.append(Int32((b * 3 + t) % 12))
            targets.append(Int32((b * 3 + t + 1) % 12))

    var initial_loss: Float32 = 0.0
    var final_loss: Float32 = 0.0
    for step in range(1, 51):
        gpt.zero_grad(ctx)
        var loss = gpt.forward(ctx, idx, targets, True, UInt64(step))
        if step == 1:
            initial_loss = loss
        gpt.backward(ctx)
        var lr = get_lr(step, tc)
        step_adamw(ctx, gpt, opt, lr, tc, step)
        final_loss = loss

    if final_loss >= 0.1 or final_loss >= initial_loss * 0.1:
        raise Error(
            "Failed to overfit single batch: initial="
            + String(initial_loss)
            + " final="
            + String(final_loss)
        )


def test_sample_deterministic(ctx: DeviceContext) raises:
    var cfg = GPTConfig(
        block_size=16,
        vocab_size=12,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
    )
    var gpt = GPT.create(ctx, cfg, batch_size=1, seq_len=16)
    gpt.init_weights(ctx, 7)

    var prompt = List[Int32]()
    prompt.append(1)
    prompt.append(2)
    prompt.append(3)

    var out1 = generate_tokens(ctx, gpt, prompt, 16, 0.8, 5, 123)
    var out2 = generate_tokens(ctx, gpt, prompt, 16, 0.8, 5, 123)
    if len(out1) != 19 or len(out2) != 19:
        raise Error("Expected prompt(3) + 16 generated tokens = 19")
    for i in range(19):
        if out1[i] != out2[i]:
            raise Error("Non-deterministic sampling at index " + String(i))


def main() raises:
    var ctx = DeviceContext()
    test_overfit_single_batch(ctx)
    test_sample_deterministic(ctx)
    print("test_e2e PASSED!")
