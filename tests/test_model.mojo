from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import GPT


def _get_param_orig(ctx: DeviceContext, gpt: GPT, which: String) raises -> List[Float32]:
    if which == "wte":
        return gpt.params.wte.to_host(ctx)
    elif which == "wpe":
        return gpt.params.wpe.to_host(ctx)
    elif which == "c_attn_w":
        return gpt.params.blocks[0].c_attn_w.to_host(ctx)
    elif which == "c_proj_w":
        return gpt.params.blocks[0].c_proj_w.to_host(ctx)
    elif which == "mlp_fc_w":
        return gpt.params.blocks[0].mlp_fc_w.to_host(ctx)
    else:
        return gpt.params.ln_f_w.to_host(ctx)


def _write_param(ctx: DeviceContext, mut gpt: GPT, which: String, vals: List[Float32]) raises:
    if which == "wte":
        var tmp = GpuTensor.from_host(ctx, vals, gpt.params.wte.d0, gpt.params.wte.d1)
        ctx.enqueue_copy(gpt.params.wte.device_buffer, tmp.device_buffer)
    elif which == "wpe":
        var tmp = GpuTensor.from_host(ctx, vals, gpt.params.wpe.d0, gpt.params.wpe.d1)
        ctx.enqueue_copy(gpt.params.wpe.device_buffer, tmp.device_buffer)
    elif which == "c_attn_w":
        var tmp = GpuTensor.from_host(ctx, vals, gpt.params.blocks[0].c_attn_w.d0, gpt.params.blocks[0].c_attn_w.d1)
        ctx.enqueue_copy(gpt.params.blocks[0].c_attn_w.device_buffer, tmp.device_buffer)
    elif which == "c_proj_w":
        var tmp = GpuTensor.from_host(ctx, vals, gpt.params.blocks[0].c_proj_w.d0, gpt.params.blocks[0].c_proj_w.d1)
        ctx.enqueue_copy(gpt.params.blocks[0].c_proj_w.device_buffer, tmp.device_buffer)
    elif which == "mlp_fc_w":
        var tmp = GpuTensor.from_host(ctx, vals, gpt.params.blocks[0].mlp_fc_w.d0, gpt.params.blocks[0].mlp_fc_w.d1)
        ctx.enqueue_copy(gpt.params.blocks[0].mlp_fc_w.device_buffer, tmp.device_buffer)
    else:
        var tmp = GpuTensor.from_host(ctx, vals, gpt.params.ln_f_w.d0, gpt.params.ln_f_w.d1)
        ctx.enqueue_copy(gpt.params.ln_f_w.device_buffer, tmp.device_buffer)
    ctx.synchronize()


def _perturb_and_check(
    ctx: DeviceContext,
    mut gpt: GPT,
    which: String,
    grad_val: Float32,
    idx: List[Int32],
    targets: List[Int32],
    elem_idx: Int,
    label: String,
) raises:
    var orig = _get_param_orig(ctx, gpt, which)
    var eps: Float32 = 1e-3

    var plus = orig.copy()
    plus[elem_idx] = orig[elem_idx] + eps
    _write_param(ctx, gpt, which, plus)
    var l_plus = gpt.forward(ctx, idx, targets, False, 0)

    var minus = orig.copy()
    minus[elem_idx] = orig[elem_idx] - eps
    _write_param(ctx, gpt, which, minus)
    var l_minus = gpt.forward(ctx, idx, targets, False, 0)

    _write_param(ctx, gpt, which, orig)

    var num_grad = (l_plus - l_minus) / (Float32(2.0) * eps)
    var diff = num_grad - grad_val
    if diff < 0.0:
        diff = -diff
    if diff >= 2e-2:
        raise Error(
            label
            + " finite-diff mismatch: analytical="
            + String(grad_val)
            + " numerical="
            + String(num_grad)
        )


def test_gpt_bounds_check(ctx: DeviceContext) raises:
    var cfg = GPTConfig(block_size=4, vocab_size=11, n_layer=1, n_head=2, n_embd=8, dropout=0.0, bias=True)
    var gpt = GPT.create(ctx, cfg, batch_size=1, seq_len=4)
    var idx = List[Int32]()
    for i in range(5):
        idx.append(Int32(i))
    var raised = False
    try:
        var _ = gpt.forward(ctx, idx, List[Int32](), False, 0)
    except:
        raised = True
    if not raised:
        raise Error("Expected bounds error when seq_len > block_size")


def test_gpt_finite_diff(ctx: DeviceContext) raises:
    var cfg = GPTConfig(block_size=8, vocab_size=11, n_layer=2, n_head=2, n_embd=16, dropout=0.0, bias=True)
    var B = 2
    var T = 4
    var gpt = GPT.create(ctx, cfg, batch_size=B, seq_len=T)
    gpt.init_weights(ctx, 1337)

    var idx = List[Int32]()
    var targets = List[Int32]()
    for i in range(B * T):
        idx.append(Int32(i % 5))
        targets.append(Int32((i + 6) % 11))

    gpt.zero_grad(ctx)
    var _ = gpt.forward(ctx, idx, targets, False, 0)
    gpt.backward(ctx)

    var dwte = gpt.grads.wte.to_host(ctx)
    var dwpe = gpt.grads.wpe.to_host(ctx)
    var dc_attn = gpt.grads.blocks[0].c_attn_w.to_host(ctx)
    var dc_proj = gpt.grads.blocks[0].c_proj_w.to_host(ctx)
    var dmlp_fc = gpt.grads.blocks[0].mlp_fc_w.to_host(ctx)
    var dln_f = gpt.grads.ln_f_w.to_host(ctx)

    _perturb_and_check(ctx, gpt, "wte", dwte[0], idx, targets, 0, "wte[0]")
    _perturb_and_check(ctx, gpt, "wpe", dwpe[3], idx, targets, 3, "wpe[3]")
    _perturb_and_check(ctx, gpt, "c_attn_w", dc_attn[5], idx, targets, 5, "c_attn_w[5]")
    _perturb_and_check(ctx, gpt, "c_proj_w", dc_proj[7], idx, targets, 7, "c_proj_w[7]")
    _perturb_and_check(ctx, gpt, "mlp_fc_w", dmlp_fc[9], idx, targets, 9, "mlp_fc_w[9]")
    _perturb_and_check(ctx, gpt, "ln_f_w", dln_f[2], idx, targets, 2, "ln_f_w[2]")


def test_gpt_weight_tying(ctx: DeviceContext) raises:
    var cfg = GPTConfig(block_size=4, vocab_size=8, n_layer=1, n_head=2, n_embd=8, dropout=0.0, bias=False)
    var gpt = GPT.create(ctx, cfg, batch_size=1, seq_len=2)
    gpt.init_weights(ctx, 99)

    # Token 7 does NOT appear in idx, only in targets -> dwte[7] must still be non-zero from lm_head!
    var idx = List[Int32]()
    idx.append(0)
    idx.append(1)
    var targets = List[Int32]()
    targets.append(7)
    targets.append(7)

    gpt.zero_grad(ctx)
    var _ = gpt.forward(ctx, idx, targets, False, 0)
    gpt.backward(ctx)

    var dwte = gpt.grads.wte.to_host(ctx)
    var norm_sq: Float32 = 0.0
    for c in range(cfg.n_embd):
        var v = dwte[7 * cfg.n_embd + c]
        norm_sq += v * v
    if norm_sq <= 1e-8:
        raise Error("Expected non-zero dwte[7] from tied lm_head gradient")


def test_gpt_token_id_bounds_check(ctx: DeviceContext) raises:
    var cfg = GPTConfig(block_size=4, vocab_size=8, n_layer=1, n_head=2, n_embd=8, dropout=0.0, bias=False)
    var gpt = GPT.create(ctx, cfg, batch_size=1, seq_len=2)
    var bad_idx = List[Int32]()
    bad_idx.append(0)
    bad_idx.append(8)  # >= vocab_size
    var raised = False
    try:
        var _ = gpt.forward(ctx, bad_idx, List[Int32](), False, 0)
    except:
        raised = True
    if not raised:
        raise Error("Expected error for out-of-range token ID in idx")

    var ok_idx = List[Int32]()
    ok_idx.append(0)
    ok_idx.append(1)
    var bad_tgt = List[Int32]()
    bad_tgt.append(0)
    bad_tgt.append(-1)  # < 0
    raised = False
    try:
        var _ = gpt.forward(ctx, ok_idx, bad_tgt, False, 0)
    except:
        raised = True
    if not raised:
        raise Error("Expected error for out-of-range token ID in targets")


def main() raises:
    var ctx = DeviceContext()
    test_gpt_bounds_check(ctx)
    test_gpt_token_id_bounds_check(ctx)
    test_gpt_finite_diff(ctx)
    test_gpt_weight_tying(ctx)
    print("test_model PASSED!")
