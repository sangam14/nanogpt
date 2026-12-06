"""Tests for unified CLI dispatcher (`cli.mojo`), validation, and end-to-end train/eval/sample/bench."""

from std.os import makedirs, remove
from max.gpu.host import DeviceContext
from nanogpt.cli import dispatch_cli
from nanogpt.cli_args import (
    has_help_flag,
    is_flag_on,
    parse_bool_flag,
    next_flag_value,
)
from nanogpt.sample import parse_token_ids, format_token_ids


def _write_uint16_bin(path: String, vals: List[Int]) raises:
    var raw = List[UInt8](capacity=len(vals) * 2)
    for i in range(len(vals)):
        var v = vals[i]
        raw.append(UInt8(v & 0xFF))
        raw.append(UInt8((v >> 8) & 0xFF))
    with open(path, "w") as f:
        f.write_bytes(raw)


def _expect_error(args: List[String], label: String) raises:
    var raised = False
    try:
        dispatch_cli(args)
    except:
        raised = True
    if not raised:
        raise Error("Expected error for: " + label)


def test_cli_helpers() raises:
    var h: List[String] = ["--arch", "gpt", "--help"]
    if not has_help_flag(h):
        raise Error("has_help_flag failed")
    if not is_flag_on(h, "--arch") or is_flag_on(h, "--missing"):
        raise Error("is_flag_on failed")
    if not parse_bool_flag("true", "--bias") or parse_bool_flag("0", "--bias"):
        raise Error("parse_bool_flag failed")

    var bad_bool = False
    try:
        var _ = parse_bool_flag("maybe", "--bias")
    except:
        bad_bool = True
    if not bad_bool:
        raise Error("Expected error on invalid bool value")

    var idx = 0
    var kv = next_flag_value(h, idx, "test")
    if kv[0] != "--arch" or kv[1] != "gpt" or idx != 2:
        raise Error("next_flag_value mismatch")

    var tids = parse_token_ids("1 4 7")
    if len(tids) != 3 or tids[1] != 4 or format_token_ids(tids) != "1 4 7":
        raise Error("token id formatting mismatch")


def test_cli_validation_and_help() raises:
    dispatch_cli(List[String]())
    var help_a: List[String] = ["--help"]
    dispatch_cli(help_a)
    var help_t: List[String] = ["train", "--help"]
    dispatch_cli(help_t)
    var help_e: List[String] = ["eval", "--help"]
    dispatch_cli(help_e)
    var help_s: List[String] = ["sample", "--help"]
    dispatch_cli(help_s)
    var help_b: List[String] = ["bench", "--help"]
    dispatch_cli(help_b)

    var e1: List[String] = ["boguscmd"]
    _expect_error(e1, "unknown subcommand")
    var e2: List[String] = ["train", "--unknown-flag", "1"]
    _expect_error(e2, "train unknown flag")
    var e3: List[String] = ["train", "--lr"]
    _expect_error(e3, "train dangling flag")
    var e4: List[String] = ["train", "--arch", "invalid_arch"]
    _expect_error(e4, "train invalid arch")
    var e5: List[String] = ["eval", "--split", "test"]
    _expect_error(e5, "eval invalid split")
    var e6: List[String] = ["bench", "--data-dir", "/tmp/does_not_exist_999999"]
    _expect_error(e6, "bench missing real dataset")


def test_cli_e2e_train_eval_sample_bench() raises:
    var tmp_dir = String("/tmp/nanogpt_cli_e2e")
    var meta_json = '{"vocab_size": 8, "itos": ["a", "b", "c", "d", "e", "f", "g", "\\n"]}'
    try:
        makedirs(tmp_dir)
    except:
        pass

    with open(tmp_dir + "/meta.json", "w") as f:
        f.write(meta_json)

    var seq = List[Int]()
    for i in range(64):
        seq.append(i % 8)
    _write_uint16_bin(tmp_dir + "/train.bin", seq)
    _write_uint16_bin(tmp_dir + "/val.bin", seq)

    var ckpt_path = tmp_dir + "/test_gpt.ckpt"
    var train_args: List[String] = [
        "train",
        "--arch", "gpt",
        "--data-dir", tmp_dir,
        "--out", ckpt_path,
        "--max-iters", "4",
        "--batch-size", "2",
        "--block-size", "8",
        "--n-layer", "1",
        "--n-head", "2",
        "--n-embd", "16",
        "--dropout", "0.0",
        "--use-rope", "true",
        "--eval-interval", "4",
        "--eval-iters", "2",
    ]
    dispatch_cli(train_args)

    var eval_args: List[String] = [
        "eval",
        "--ckpt", ckpt_path,
        "--data-dir", tmp_dir,
        "--split", "val",
        "--batch-size", "2",
        "--eval-iters", "2",
    ]
    dispatch_cli(eval_args)

    var sample_args: List[String] = [
        "sample",
        "--ckpt", ckpt_path,
        "--meta", tmp_dir + "/meta.json",
        "--prompt", "abc",
        "--max-new-tokens", "5",
        "--kv-cache", "true",
    ]
    dispatch_cli(sample_args)

    var bench_args: List[String] = [
        "bench",
        "--arch", "gpt",
        "--data-dir", tmp_dir,
        "--vocab-size", "8",
        "--batch-size", "2",
        "--block-size", "8",
        "--n-layer", "1",
        "--n-head", "2",
        "--n-embd", "16",
        "--iters", "2",
    ]
    dispatch_cli(bench_args)

    var cleanup_paths: List[String] = [
        tmp_dir + "/meta.json",
        tmp_dir + "/train.bin",
        tmp_dir + "/val.bin",
        ckpt_path,
    ]
    for i in range(len(cleanup_paths)):
        try:
            remove(cleanup_paths[i])
        except:
            pass


def main() raises:
    test_cli_helpers()
    test_cli_validation_and_help()
    test_cli_e2e_train_eval_sample_bench()
    print("test_cli PASSED!")
