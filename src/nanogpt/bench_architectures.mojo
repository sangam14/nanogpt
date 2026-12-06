"""Convenience entrypoint to benchmark all 9 LM and Vision architectures (`bench --arch all`)."""

from nanogpt.bench import run_bench
from nanogpt.cli_args import argv_to_list, has_help_flag


def main() raises:
    var args = argv_to_list()
    if has_help_flag(args):
        run_bench(args)
        return
    var forwarded: List[String] = ["--arch", "all"]
    var has_iters = False
    for i in range(len(args)):
        if args[i] == "--iters":
            has_iters = True
        forwarded.append(args[i])
    if not has_iters:
        forwarded.append("--iters")
        forwarded.append("100")
    run_bench(forwarded)
