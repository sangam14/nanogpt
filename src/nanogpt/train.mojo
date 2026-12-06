"""Training CLI and AdamW + cosine-LR loop for nanoGPT on Apple Silicon Metal."""

from std.math import cos, sqrt
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.data import Dataset, CharTokenizer
from nanogpt.tensor import GpuTensor
from nanogpt.model import GPT, GPTParameters, AdamWState
from nanogpt.kernels.optimizer import grad_norm_sq_into, scale_tensor, adamw_step
from nanogpt.checkpoint import save_checkpoint_with_opt, load_checkpoint_into


def get_lr(step: Int, tc: TrainConfig) -> Float32:
    """Linear warmup followed by cosine learning-rate decay."""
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


def _compute_global_grad_norm(ctx: DeviceContext, gpt: GPT) raises -> Float32:
    var n_slots = 4 + gpt.config.n_layer * 12
    var scratch = GpuTensor.zeros(ctx, n_slots)
    var s = 0
    grad_norm_sq_into(ctx, gpt.grads.wte, scratch, s); s += 1
    grad_norm_sq_into(ctx, gpt.grads.wpe, scratch, s); s += 1
    grad_norm_sq_into(ctx, gpt.grads.ln_f_w, scratch, s); s += 1
    if gpt.config.bias:
        grad_norm_sq_into(ctx, gpt.grads.ln_f_b, scratch, s); s += 1
    for l in range(gpt.config.n_layer):
        grad_norm_sq_into(ctx, gpt.grads.blocks[l].ln1_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, gpt.grads.blocks[l].c_attn_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, gpt.grads.blocks[l].c_proj_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, gpt.grads.blocks[l].ln2_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, gpt.grads.blocks[l].mlp_fc_w, scratch, s); s += 1
        grad_norm_sq_into(ctx, gpt.grads.blocks[l].mlp_proj_w, scratch, s); s += 1
        if gpt.config.bias:
            grad_norm_sq_into(ctx, gpt.grads.blocks[l].ln1_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, gpt.grads.blocks[l].c_attn_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, gpt.grads.blocks[l].c_proj_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, gpt.grads.blocks[l].ln2_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, gpt.grads.blocks[l].mlp_fc_b, scratch, s); s += 1
            grad_norm_sq_into(ctx, gpt.grads.blocks[l].mlp_proj_b, scratch, s); s += 1
    var vals = scratch.to_host(ctx)
    var sum_sq: Float32 = 0.0
    for i in range(s):
        sum_sq += vals[i]
    return sqrt(sum_sq)


def _scale_all_grads(ctx: DeviceContext, mut gpt: GPT, scale: Float32) raises:
    scale_tensor(ctx, gpt.grads.wte, scale)
    scale_tensor(ctx, gpt.grads.wpe, scale)
    scale_tensor(ctx, gpt.grads.ln_f_w, scale)
    if gpt.config.bias:
        scale_tensor(ctx, gpt.grads.ln_f_b, scale)
    for l in range(gpt.config.n_layer):
        scale_tensor(ctx, gpt.grads.blocks[l].ln1_w, scale)
        scale_tensor(ctx, gpt.grads.blocks[l].c_attn_w, scale)
        scale_tensor(ctx, gpt.grads.blocks[l].c_proj_w, scale)
        scale_tensor(ctx, gpt.grads.blocks[l].ln2_w, scale)
        scale_tensor(ctx, gpt.grads.blocks[l].mlp_fc_w, scale)
        scale_tensor(ctx, gpt.grads.blocks[l].mlp_proj_w, scale)
        if gpt.config.bias:
            scale_tensor(ctx, gpt.grads.blocks[l].ln1_b, scale)
            scale_tensor(ctx, gpt.grads.blocks[l].c_attn_b, scale)
            scale_tensor(ctx, gpt.grads.blocks[l].c_proj_b, scale)
            scale_tensor(ctx, gpt.grads.blocks[l].ln2_b, scale)
            scale_tensor(ctx, gpt.grads.blocks[l].mlp_fc_b, scale)
            scale_tensor(ctx, gpt.grads.blocks[l].mlp_proj_b, scale)


def step_adamw(
    ctx: DeviceContext,
    mut gpt: GPT,
    mut opt: AdamWState,
    lr: Float32,
    tc: TrainConfig,
    step: Int,
) raises:
    """Clip gradients if `grad_clip > 0` and apply one AdamW step to all weights."""
    if tc.grad_clip > 0.0:
        var norm = _compute_global_grad_norm(ctx, gpt)
        if norm > tc.grad_clip:
            _scale_all_grads(ctx, gpt, tc.grad_clip / norm)

    var b1 = tc.beta1
    var b2 = tc.beta2
    var wd = tc.weight_decay
    var eps = Float32(1e-8)

    adamw_step(ctx, gpt.params.wte, gpt.grads.wte, opt.m.wte, opt.v.wte, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, gpt.params.wpe, gpt.grads.wpe, opt.m.wpe, opt.v.wpe, lr, b1, b2, eps, wd, step)
    adamw_step(ctx, gpt.params.ln_f_w, gpt.grads.ln_f_w, opt.m.ln_f_w, opt.v.ln_f_w, lr, b1, b2, eps, 0.0, step)
    if gpt.config.bias:
        adamw_step(ctx, gpt.params.ln_f_b, gpt.grads.ln_f_b, opt.m.ln_f_b, opt.v.ln_f_b, lr, b1, b2, eps, 0.0, step)

    for l in range(gpt.config.n_layer):
        adamw_step(ctx, gpt.params.blocks[l].ln1_w, gpt.grads.blocks[l].ln1_w, opt.m.blocks[l].ln1_w, opt.v.blocks[l].ln1_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, gpt.params.blocks[l].c_attn_w, gpt.grads.blocks[l].c_attn_w, opt.m.blocks[l].c_attn_w, opt.v.blocks[l].c_attn_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, gpt.params.blocks[l].c_proj_w, gpt.grads.blocks[l].c_proj_w, opt.m.blocks[l].c_proj_w, opt.v.blocks[l].c_proj_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, gpt.params.blocks[l].ln2_w, gpt.grads.blocks[l].ln2_w, opt.m.blocks[l].ln2_w, opt.v.blocks[l].ln2_w, lr, b1, b2, eps, 0.0, step)
        adamw_step(ctx, gpt.params.blocks[l].mlp_fc_w, gpt.grads.blocks[l].mlp_fc_w, opt.m.blocks[l].mlp_fc_w, opt.v.blocks[l].mlp_fc_w, lr, b1, b2, eps, wd, step)
        adamw_step(ctx, gpt.params.blocks[l].mlp_proj_w, gpt.grads.blocks[l].mlp_proj_w, opt.m.blocks[l].mlp_proj_w, opt.v.blocks[l].mlp_proj_w, lr, b1, b2, eps, wd, step)
        if gpt.config.bias:
            adamw_step(ctx, gpt.params.blocks[l].ln1_b, gpt.grads.blocks[l].ln1_b, opt.m.blocks[l].ln1_b, opt.v.blocks[l].ln1_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, gpt.params.blocks[l].c_attn_b, gpt.grads.blocks[l].c_attn_b, opt.m.blocks[l].c_attn_b, opt.v.blocks[l].c_attn_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, gpt.params.blocks[l].c_proj_b, gpt.grads.blocks[l].c_proj_b, opt.m.blocks[l].c_proj_b, opt.v.blocks[l].c_proj_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, gpt.params.blocks[l].ln2_b, gpt.grads.blocks[l].ln2_b, opt.m.blocks[l].ln2_b, opt.v.blocks[l].ln2_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, gpt.params.blocks[l].mlp_fc_b, gpt.grads.blocks[l].mlp_fc_b, opt.m.blocks[l].mlp_fc_b, opt.v.blocks[l].mlp_fc_b, lr, b1, b2, eps, 0.0, step)
            adamw_step(ctx, gpt.params.blocks[l].mlp_proj_b, gpt.grads.blocks[l].mlp_proj_b, opt.m.blocks[l].mlp_proj_b, opt.v.blocks[l].mlp_proj_b, lr, b1, b2, eps, 0.0, step)
    ctx.synchronize()


def _estimate_val_loss(
    ctx: DeviceContext,
    mut gpt: GPT,
    val_ds: Dataset,
    tc: TrainConfig,
) raises -> Float32:
    var rng: UInt64 = 9999
    var total: Float32 = 0.0
    for _ in range(tc.eval_iters):
        var batch = val_ds.get_batch(tc.batch_size, gpt.config.block_size, rng)
        total += gpt.forward(ctx, batch[0], batch[1], False, 0)
    return total / Float32(tc.eval_iters)


def main() raises:
    var data_dir = String("data/shakespeare_char")
    var out_path = String("ckpt_shakespeare.ckpt")
    var max_iters = 500
    var batch_size = 8
    var block_size = 128
    var n_layer = 4
    var n_head = 4
    var n_embd = 128
    var dropout = Float32(0.2)
    var lr = Float32(1e-3)
    var eval_interval = 100
    var grad_accum = 1
    var bias = False
    var resume_path = String("")

    var args = argv()
    var i = 1
    while i + 1 < len(args):
        var flag = String(args[i])
        var val = String(args[i + 1])
        if flag == "--data-dir":
            data_dir = val
        elif flag == "--out":
            out_path = val
        elif flag == "--resume":
            resume_path = val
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
        elif flag == "--dropout":
            dropout = Float32(atof(val))
        elif flag == "--lr":
            lr = Float32(atof(val))
        elif flag == "--eval-interval":
            eval_interval = atol(val)
        elif flag == "--grad-accum":
            grad_accum = atol(val)
        elif flag == "--bias":
            bias = (val == "1" or val == "true")
        i += 2

    if (
        max_iters <= 0
        or batch_size <= 0
        or block_size <= 0
        or eval_interval <= 0
        or grad_accum <= 0
    ):
        raise Error(
            "train: --max-iters, --batch-size, --block-size, --eval-interval, and --grad-accum must be > 0"
        )

    var tok = CharTokenizer.load(data_dir + "/meta.json")
    var train_ds = Dataset.load(data_dir + "/train.bin")
    var val_ds = Dataset.load(data_dir + "/val.bin")

    var cfg = GPTConfig(
        block_size=block_size,
        vocab_size=tok.vocab_size(),
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        bias=bias,
    )
    var tc = TrainConfig(
        batch_size=batch_size,
        max_iters=max_iters,
        learning_rate=lr,
        min_lr=lr * Float32(0.1),
        warmup_iters=min(100, max_iters // 10),
        lr_decay_iters=max_iters,
        grad_accum_steps=grad_accum,
        eval_interval=eval_interval,
    )

    var ctx = DeviceContext()
    var gpt = GPT.create(ctx, cfg, batch_size, block_size)
    gpt.init_weights(ctx, tc.seed)
    var opt = AdamWState.create(ctx, cfg)
    var start_step = 1
    var best_val = Float32(1e30)
    if resume_path != "":
        var resumed = load_checkpoint_into(ctx, resume_path, gpt, opt)
        start_step = resumed[0] + 1
        best_val = resumed[1]
        print("Resumed from " + resume_path + " at step " + String(start_step - 1))

    print("Training nanoGPT (Metal GPU): params=" + String(gpt.num_parameters()))
    var rng = tc.seed + UInt64(start_step)
    var inv_accum = Float32(1.0) / Float32(grad_accum)

    for step in range(start_step, max_iters + 1):
        var t0 = perf_counter_ns()
        gpt.zero_grad(ctx)
        var loss_accum: Float32 = 0.0
        for _ in range(grad_accum):
            var batch = train_ds.get_batch(batch_size, block_size, rng)
            var l = gpt.forward(ctx, batch[0], batch[1], True, rng)
            loss_accum += l * inv_accum
            gpt.backward(ctx)
        if grad_accum > 1:
            _scale_all_grads(ctx, gpt, inv_accum)

        var cur_lr = get_lr(step, tc)
        step_adamw(ctx, gpt, opt, cur_lr, tc, step)
        var dt_ms = Float64(perf_counter_ns() - t0) / 1e6

        if step == 1 or step % 10 == 0:
            print(
                "step "
                + String(step)
                + "/"
                + String(max_iters)
                + " | loss="
                + String(loss_accum)
                + " | lr="
                + String(cur_lr)
                + " | "
                + String(Int(dt_ms))
                + " ms"
            )

        if step % eval_interval == 0 or step == max_iters:
            var vloss = _estimate_val_loss(ctx, gpt, val_ds, tc)
            print("  [eval] step=" + String(step) + " val_loss=" + String(vloss))
            if vloss < best_val:
                best_val = vloss
                save_checkpoint_with_opt(ctx, out_path, gpt, opt, step, vloss)
                print("  [ckpt] saved to " + out_path)
