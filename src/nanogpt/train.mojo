"""Unified Training CLI & AdamW + cosine-LR loop for nanoGPT & architectures on Metal GPU."""

from std.math import cos, sqrt
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig, TrainConfig
from nanogpt.data import Dataset, CharTokenizer, PackedDataset, PrefetchLoader
from nanogpt.tensor import GpuTensor
from nanogpt.model import GPT, GPTParameters, AdamWState
from nanogpt.kernels.optimizer import grad_norm_sq_into, scale_tensor, adamw_step
from nanogpt.checkpoint import save_checkpoint_with_opt, load_checkpoint_into
from nanogpt.architectures.moe import MoEConfig, MoELM, step_moe_adamw
from nanogpt.architectures.mamba import MambaConfig, MambaLM, step_mamba_adamw
from nanogpt.architectures.rnn_lstm import RNNConfig, RNNLM, step_rnn_adamw, LSTMLM, step_lstm_adamw
from nanogpt.train_vit import run_train_vit
from nanogpt.train_mtp import run_train_mtp
from nanogpt.cli_args import (
    argv_to_list,
    has_help_flag,
    is_flag_on,
    next_flag_value,
    parse_bool_flag,
    load_char_tokenizer,
    load_text_dataset,
    log_train_step,
)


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


def _post_gpt_step(
    ctx: DeviceContext,
    mut gpt: GPT,
    mut opt: AdamWState,
    val_ds: Dataset,
    tc: TrainConfig,
    step: Int,
    max_iters: Int,
    eval_interval: Int,
    out_path: String,
    loss_accum: Float32,
    cur_lr: Float32,
    dt_ms: Float64,
    mut best_val: Float32,
) raises:
    if step == 1 or step % 10 == 0 or step == max_iters:
        log_train_step(step, max_iters, loss_accum, cur_lr, dt_ms)
    if step % eval_interval == 0 or step == max_iters:
        var vloss = _estimate_val_loss(ctx, gpt, val_ds, tc)
        print("  [eval] step=" + String(step) + " val_loss=" + String(vloss))
        if vloss < best_val and out_path != "":
            best_val = vloss
            save_checkpoint_with_opt(ctx, out_path, gpt, opt, step, vloss)
            print("  [ckpt] saved to " + out_path)


def _find_arch(args: List[String]) -> String:
    for i in range(len(args) - 1):
        if args[i] == "--arch":
            return args[i + 1]
    return "gpt"


def print_train_help():
    print(
        "Usage: train [OPTIONS]\n\n"
        "Architecture selection:\n"
        "  --arch NAME          LM: gpt | moe | mamba | rnn | lstm | mtp\n"
        "                       Vision: vit | mixer | resnet | dit  (default: gpt)\n\n"
        "Common LM options:\n"
        "  --data-dir DIR       Dataset dir (train.bin, val.bin, meta.json) (default: data/shakespeare_char)\n"
        "  --out PATH           Checkpoint output path (empty to skip)   (default: ckpt_shakespeare.ckpt)\n"
        "  --resume PATH        Resume GPT checkpoint path\n"
        "  --max-iters N        Training steps                             (default: 500)\n"
        "  --batch-size N       Sequences per micro-batch                  (default: 8)\n"
        "  --block-size N       Context window length                      (default: 128)\n"
        "  --n-layer N          Number of blocks/layers                    (default: 4)\n"
        "  --n-head N           Attention heads (gpt/moe)                  (default: 4)\n"
        "  --n-embd N           Embedding/hidden width                     (default: 128)\n"
        "  --dropout F          Dropout prob (gpt)                         (default: 0.2)\n"
        "  --lr F               Peak learning rate                         (default: 1e-3)\n"
        "  --min-lr F           Cosine decay minimum LR                    (default: 0.1 * lr)\n"
        "  --weight-decay F     AdamW weight decay                         (default: 0.1)\n"
        "  --eval-interval N    Validation frequency in steps              (default: 100)\n"
        "  --eval-iters N       Validation batches per eval                (default: 10)\n"
        "  --grad-accum N       Gradient accumulation micro-steps (gpt)    (default: 1)\n"
        "  --bias BOOL          Use bias in linear/LN layers (gpt)         (default: false)\n"
        "  --use-rope BOOL      Enable Rotary Position Embeddings (gpt)    (default: false)\n"
        "  --packed BOOL        Use sequence packing + prefetch + doc mask (default: false)\n"
        "  --eot-token N        Document separator ID when --packed true   (default: 0)\n"
        "  --seed N             PRNG seed                                  (default: 1337)\n\n"
        "MoE / Mamba extras:\n"
        "  --n-experts N        MoE expert count (default: 4)    --top-k N    MoE top-k (default: 2)\n"
        "  --aux-coeff F        MoE aux loss weight (default: 0.01)\n"
        "  --d-state N          Mamba SSM state dim (default: 16) --d-conv N  Mamba conv (default: 4)\n"
        "  --expand N           Mamba inner expansion (default: 2)\n"
        "  -h, --help           Show this help message"
    )


def run_train(args: List[String]) raises:
    var arch = _find_arch(args)
    if arch == "vit" or arch == "mixer" or arch == "resnet" or arch == "dit":
        run_train_vit(args)
        return
    if arch == "mtp":
        run_train_mtp(args)
        return
    if has_help_flag(args):
        print_train_help()
        return

    var data_dir = String("data/shakespeare_char")
    var out_path = String("ckpt_shakespeare.ckpt")
    var resume_path = String("")
    var max_iters = 500
    var batch_size = 8
    var block_size = 128
    var n_layer = 4
    var n_head = 4
    var n_embd = 128
    var dropout = Float32(0.2)
    var lr = Float32(1e-3)
    var min_lr = Float32(-1.0)
    var weight_decay = Float32(0.1)
    var eval_interval = 100
    var eval_iters = 10
    var grad_accum = 1
    var bias = False
    var use_rope = False
    var packed = False
    var eot_token = 0
    var seed = UInt64(1337)
    var n_experts = 4
    var top_k = 2
    var aux_coeff = Float32(0.01)
    var d_state = 16
    var d_conv = 4
    var expand = 2

    var i = 0
    while i < len(args):
        var kv = next_flag_value(args, i, "train")
        var flag = kv[0]
        var val = kv[1]
        if flag == "--arch":
            arch = val
        elif flag == "--data-dir":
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
        elif flag == "--min-lr":
            min_lr = Float32(atof(val))
        elif flag == "--weight-decay":
            weight_decay = Float32(atof(val))
        elif flag == "--eval-interval":
            eval_interval = atol(val)
        elif flag == "--eval-iters":
            eval_iters = atol(val)
        elif flag == "--grad-accum":
            grad_accum = atol(val)
        elif flag == "--bias":
            bias = parse_bool_flag(val, "--bias")
        elif flag == "--use-rope":
            use_rope = parse_bool_flag(val, "--use-rope")
        elif flag == "--packed":
            packed = parse_bool_flag(val, "--packed")
        elif flag == "--eot-token":
            eot_token = atol(val)
        elif flag == "--seed":
            seed = UInt64(atol(val))
        elif flag == "--n-experts":
            n_experts = atol(val)
        elif flag == "--top-k":
            top_k = atol(val)
        elif flag == "--aux-coeff":
            aux_coeff = Float32(atof(val))
        elif flag == "--d-state":
            d_state = atol(val)
        elif flag == "--d-conv":
            d_conv = atol(val)
        elif flag == "--expand":
            expand = atol(val)
        else:
            raise Error("train: unknown flag '" + flag + "' (use --help)")

    if max_iters <= 0 or batch_size <= 0 or block_size <= 0 or eval_interval <= 0 or grad_accum <= 0 or eval_iters <= 0:
        raise Error("train: --max-iters, --batch-size, --block-size, --eval-interval, --eval-iters, and --grad-accum must be > 0")
    if arch != "gpt" and arch != "moe" and arch != "mamba" and arch != "rnn" and arch != "lstm":
        raise Error("train: unknown --arch '" + arch + "' (use --help)")

    if min_lr < 0.0:
        min_lr = lr * Float32(0.1)

    var tok = load_char_tokenizer(data_dir)
    var train_ds = load_text_dataset(data_dir, "train")
    var val_ds = load_text_dataset(data_dir, "val")
    var vocab_size = tok.vocab_size()

    var tc = TrainConfig(
        batch_size=batch_size,
        max_iters=max_iters,
        learning_rate=lr,
        min_lr=min_lr,
        warmup_iters=min(100, max_iters // 10),
        lr_decay_iters=max_iters,
        weight_decay=weight_decay,
        grad_accum_steps=grad_accum,
        eval_interval=eval_interval,
        eval_iters=eval_iters,
        seed=seed,
    )
    var ctx = DeviceContext()

    if arch == "gpt":
        var cfg = GPTConfig(
            block_size=block_size, vocab_size=vocab_size, n_layer=n_layer,
            n_head=n_head, n_embd=n_embd, dropout=dropout, bias=bias, use_rope=use_rope,
        )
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

        print(
            "Training GPT (Metal GPU): params=" + String(gpt.num_parameters())
            + " | rope=" + String(use_rope)
            + " | packed=" + String(packed)
        )
        var rng = tc.seed + UInt64(start_step)
        var inv_accum = Float32(1.0) / Float32(grad_accum)

        if packed:
            var tok_copy = train_ds.tokens.copy()
            var pds = PackedDataset(tok_copy^, eot_token=Int32(eot_token))
            var loader = PrefetchLoader(pds^, batch_size, block_size)
            for step in range(start_step, max_iters + 1):
                var t0 = perf_counter_ns()
                gpt.zero_grad(ctx)
                var loss_accum: Float32 = 0.0
                for _ in range(grad_accum):
                    var batch = loader.next_batch()
                    loss_accum += gpt.forward(ctx, batch[0], batch[1], True, rng, batch[2]) * inv_accum
                    gpt.backward(ctx)
                if grad_accum > 1:
                    _scale_all_grads(ctx, gpt, inv_accum)
                var cur_lr = get_lr(step, tc)
                step_adamw(ctx, gpt, opt, cur_lr, tc, step)
                _post_gpt_step(ctx, gpt, opt, val_ds, tc, step, max_iters, eval_interval, out_path, loss_accum, cur_lr, Float64(perf_counter_ns() - t0) / 1e6, best_val)
        else:
            for step in range(start_step, max_iters + 1):
                var t0 = perf_counter_ns()
                gpt.zero_grad(ctx)
                var loss_accum: Float32 = 0.0
                for _ in range(grad_accum):
                    var batch = train_ds.get_batch(batch_size, block_size, rng)
                    loss_accum += gpt.forward(ctx, batch[0], batch[1], True, rng) * inv_accum
                    gpt.backward(ctx)
                if grad_accum > 1:
                    _scale_all_grads(ctx, gpt, inv_accum)
                var cur_lr = get_lr(step, tc)
                step_adamw(ctx, gpt, opt, cur_lr, tc, step)
                _post_gpt_step(ctx, gpt, opt, val_ds, tc, step, max_iters, eval_interval, out_path, loss_accum, cur_lr, Float64(perf_counter_ns() - t0) / 1e6, best_val)
        return

    var rng = tc.seed
    if arch == "moe":
        var cfg = MoEConfig(
            vocab_size=vocab_size, block_size=block_size, n_layer=n_layer,
            n_head=n_head, n_embd=n_embd, n_experts=n_experts, top_k=top_k,
            aux_loss_coeff=aux_coeff,
        )
        var m = MoELM.create(ctx, cfg, batch_size)
        m.init_weights(ctx, Int(seed))
        print("Training MoE (Metal GPU): experts=" + String(n_experts) + " top_k=" + String(top_k))
        for step in range(1, max_iters + 1):
            var t0 = perf_counter_ns()
            var batch = train_ds.get_batch(batch_size, block_size, rng)
            var loss = m.forward_loss(ctx, batch[0], batch[1])
            m.backward(ctx, batch[0])
            var cur_lr = get_lr(step, tc)
            step_moe_adamw(ctx, m, cur_lr, tc.beta1, tc.beta2, Float32(1e-8), weight_decay, step)
            var dt_ms = Float64(perf_counter_ns() - t0) / 1e6
            if step == 1 or step % 10 == 0 or step == max_iters:
                log_train_step(step, max_iters, loss, cur_lr, dt_ms)
    elif arch == "mamba":
        var cfg = MambaConfig(
            vocab_size=vocab_size, block_size=block_size, n_layer=n_layer,
            n_embd=n_embd, d_state=d_state, d_conv=d_conv, expand=expand,
        )
        var m = MambaLM.create(ctx, cfg, batch_size)
        m.init_weights(ctx, Int(seed))
        print("Training Mamba SSM (Metal GPU): d_state=" + String(d_state) + " d_conv=" + String(d_conv) + " expand=" + String(expand))
        for step in range(1, max_iters + 1):
            var t0 = perf_counter_ns()
            var batch = train_ds.get_batch(batch_size, block_size, rng)
            var loss = m.forward_loss(ctx, batch[0], batch[1])
            m.backward(ctx, batch[0])
            var cur_lr = get_lr(step, tc)
            step_mamba_adamw(ctx, m, cur_lr, tc.beta1, tc.beta2, Float32(1e-8), weight_decay, step)
            var dt_ms = Float64(perf_counter_ns() - t0) / 1e6
            if step == 1 or step % 10 == 0 or step == max_iters:
                log_train_step(step, max_iters, loss, cur_lr, dt_ms)
    elif arch == "rnn":
        var cfg = RNNConfig(vocab_size=vocab_size, n_embd=n_embd, hidden_size=n_embd)
        var m = RNNLM.create(ctx, cfg, batch_size, block_size)
        m.init_weights(ctx, seed)
        print("Training RNN (Metal GPU): hidden=" + String(n_embd))
        for step in range(1, max_iters + 1):
            var t0 = perf_counter_ns()
            var batch = train_ds.get_batch(batch_size, block_size, rng)
            m.zero_grad(ctx)
            var loss = m.forward(ctx, batch[0], batch[1])
            m.backward(ctx)
            var cur_lr = get_lr(step, tc)
            step_rnn_adamw(ctx, m, cur_lr, tc, step)
            var dt_ms = Float64(perf_counter_ns() - t0) / 1e6
            if step == 1 or step % 10 == 0 or step == max_iters:
                log_train_step(step, max_iters, loss, cur_lr, dt_ms)
    else:
        var cfg = RNNConfig(vocab_size=vocab_size, n_embd=n_embd, hidden_size=n_embd)
        var m = LSTMLM.create(ctx, cfg, batch_size, block_size)
        m.init_weights(ctx, seed)
        print("Training LSTM (Metal GPU): hidden=" + String(n_embd))
        for step in range(1, max_iters + 1):
            var t0 = perf_counter_ns()
            var batch = train_ds.get_batch(batch_size, block_size, rng)
            m.zero_grad(ctx)
            var loss = m.forward(ctx, batch[0], batch[1])
            m.backward(ctx)
            var cur_lr = get_lr(step, tc)
            step_lstm_adamw(ctx, m, cur_lr, tc, step)
            var dt_ms = Float64(perf_counter_ns() - t0) / 1e6
            if step == 1 or step % 10 == 0 or step == max_iters:
                log_train_step(step, max_iters, loss, cur_lr, dt_ms)


def main() raises:
    run_train(argv_to_list())
