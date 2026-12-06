"""Unified CLI dispatcher entrypoint (`train`, `eval`, `sample`, `bench`)."""

from std.math import exp
from max.gpu.host import DeviceContext
from nanogpt.data import CharTokenizer
from nanogpt.checkpoint import load_checkpoint
from nanogpt.train import run_train
from nanogpt.sample import (
    run_sample,
    print_sample_help,
    parse_token_ids,
    format_token_ids,
)
from nanogpt.speculative import speculative_generate
from nanogpt.bench import run_bench
from nanogpt.cli_args import (
    argv_to_list,
    has_help_flag,
    is_flag_on,
    next_flag_value,
    load_text_dataset,
)


def print_cli_help():
    print(
        "nanoGPT Mojo + Apple Silicon Metal CLI\n\n"
        "Usage: mojo -I src src/nanogpt/cli.mojo <subcommand> [OPTIONS]\n\n"
        "Subcommands:\n"
        "  train     Train LM (gpt, moe, mamba, rnn, lstm, mtp) or Vision (vit, mixer, resnet, dit)\n"
        "  eval      Evaluate a saved GPT checkpoint on val/train split (loss & perplexity)\n"
        "  sample    Generate tokens from a GPT checkpoint (KV cache or speculative decoding)\n"
        "  bench     Measure Metal GPU throughput and loss on real datasets\n\n"
        "Run `<subcommand> --help` for full options on any subcommand."
    )


def print_eval_help():
    print(
        "Usage: cli.mojo eval [OPTIONS]\n\n"
        "Evaluate a saved GPT checkpoint on real tokens:\n"
        "  --ckpt PATH            GPT checkpoint path         (default: ckpt_shakespeare.ckpt)\n"
        "  --data-dir DIR         Dataset directory           (default: data/shakespeare_char)\n"
        "  --split NAME           Dataset split (val|train)   (default: val)\n"
        "  --batch-size N         Evaluation batch size       (default: 8)\n"
        "  --eval-iters N         Number of batches to average(default: 20)\n"
        "  -h, --help             Show this help message"
    )


def run_eval(args: List[String]) raises:
    if has_help_flag(args):
        print_eval_help()
        return

    var ckpt_path = String("ckpt_shakespeare.ckpt")
    var data_dir = String("data/shakespeare_char")
    var split = String("val")
    var batch_size = 8
    var eval_iters = 20

    var i = 0
    while i < len(args):
        var kv = next_flag_value(args, i, "eval")
        var flag = kv[0]
        var val = kv[1]
        if flag == "--ckpt":
            ckpt_path = val
        elif flag == "--data-dir":
            data_dir = val
        elif flag == "--split":
            split = val
        elif flag == "--batch-size":
            batch_size = atol(val)
        elif flag == "--eval-iters":
            eval_iters = atol(val)
        else:
            raise Error("eval: unknown flag '" + flag + "' (use --help)")

    if batch_size <= 0 or eval_iters <= 0:
        raise Error("eval: --batch-size and --eval-iters must be > 0")
    if split != "val" and split != "train":
        raise Error("eval: --split must be 'val' or 'train', got '" + split + "'")

    var ds = load_text_dataset(data_dir, split)
    var ctx = DeviceContext()
    var loaded = load_checkpoint(ctx, ckpt_path, batch_size=batch_size, seq_len=0)
    var T = loaded[0].config.block_size
    var rng = UInt64(9999)
    var total_loss = Float32(0.0)
    for _ in range(eval_iters):
        var batch = ds.get_batch(batch_size, T, rng)
        total_loss += loaded[0].forward(ctx, batch[0], batch[1], False, 0)
    var mean_loss = total_loss / Float32(eval_iters)
    var ppl = exp(mean_loss)
    print(
        "eval: ckpt=" + ckpt_path
        + " | split=" + split
        + " | step=" + String(loaded[1])
        + " | loss=" + String(mean_loss)
        + " | ppl=" + String(ppl)
    )


def _run_speculative_sample(args: List[String]) raises:
    var ckpt_path = String("ckpt_shakespeare.ckpt")
    var draft_ckpt = String("")
    var meta_path = String("")
    var prompt_text = String("\n")
    var tokens_str = String("")
    var max_new_tokens = 100
    var temperature = Float32(0.8)
    var top_k = 40
    var gamma = 4
    var seed = UInt64(1337)

    var i = 0
    while i < len(args):
        var kv = next_flag_value(args, i, "sample")
        var flag = kv[0]
        var val = kv[1]
        if flag == "--ckpt":
            ckpt_path = val
        elif flag == "--draft-ckpt":
            draft_ckpt = val
        elif flag == "--meta":
            meta_path = val
        elif flag == "--prompt":
            prompt_text = val
        elif flag == "--tokens":
            tokens_str = val
        elif flag == "--max-new-tokens":
            max_new_tokens = atol(val)
        elif flag == "--temperature":
            temperature = Float32(atof(val))
        elif flag == "--top-k":
            top_k = atol(val)
        elif flag == "--gamma":
            gamma = atol(val)
        elif flag == "--seed":
            seed = UInt64(atol(val))
        elif flag == "--kv-cache":
            pass  # speculative decoding uses draft KV cache inherently
        else:
            raise Error("sample: unknown flag '" + flag + "' (use --help)")

    if max_new_tokens < 0 or top_k < 0 or temperature < 0.0 or gamma <= 0:
        raise Error("sample: --gamma must be > 0 and --max-new-tokens/--top-k/--temperature >= 0")

    var ctx = DeviceContext()
    var target_loaded = load_checkpoint(ctx, ckpt_path, batch_size=1, seq_len=0)
    var draft_loaded = load_checkpoint(ctx, draft_ckpt, batch_size=1, seq_len=0)

    var prompt_ids: List[Int32]
    if meta_path != "":
        var tok = CharTokenizer.load(meta_path)
        prompt_ids = tok.encode(prompt_text)
        var out_ids = speculative_generate(
            ctx, target_loaded[0], draft_loaded[0], prompt_ids, max_new_tokens, gamma, temperature, top_k, seed
        )
        print(tok.decode(out_ids))
    else:
        prompt_ids = parse_token_ids(tokens_str)
        var out_ids = speculative_generate(
            ctx, target_loaded[0], draft_loaded[0], prompt_ids, max_new_tokens, gamma, temperature, top_k, seed
        )
        print(format_token_ids(out_ids))


def dispatch_cli(args: List[String]) raises:
    """Route `<subcommand> [OPTIONS]` to `train`, `eval`, `sample`, or `bench`."""
    if len(args) == 0 or args[0] == "--help" or args[0] == "-h":
        print_cli_help()
        return

    var subcmd = args[0]
    var sub_args = List[String]()
    for i in range(1, len(args)):
        sub_args.append(args[i])

    if subcmd == "train":
        run_train(sub_args)
    elif subcmd == "eval":
        run_eval(sub_args)
    elif subcmd == "sample":
        if has_help_flag(sub_args):
            print_sample_help()
            print("  --draft-ckpt PATH      Optional draft checkpoint for speculative decoding")
            print("  --gamma N              Speculative lookahead tokens (default: 4)")
            return
        if is_flag_on(sub_args, "--draft-ckpt"):
            _run_speculative_sample(sub_args)
        else:
            run_sample(sub_args)
    elif subcmd == "bench":
        run_bench(sub_args)
    else:
        raise Error(
            "cli: unknown subcommand '"
            + subcmd
            + "' (expected: train | eval | sample | bench; run with --help)"
        )


def main() raises:
    dispatch_cli(argv_to_list())
