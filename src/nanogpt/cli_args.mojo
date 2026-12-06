"""Shared CLI argument parsing and dataset-loading helpers."""

from std.sys import argv
from nanogpt.data import Dataset, CharTokenizer, ImageDataset


def argv_to_list(start: Int = 1) -> List[String]:
    """Copy `sys.argv()` starting at index `start` into a `List[String]`."""
    var raw = argv()
    var out = List[String]()
    for i in range(start, len(raw)):
        out.append(String(raw[i]))
    return out^


def has_help_flag(args: List[String]) -> Bool:
    """Return True if `--help` or `-h` appears anywhere in `args`."""
    for i in range(len(args)):
        if args[i] == "--help" or args[i] == "-h":
            return True
    return False


def is_flag_on(args: List[String], target: String) -> Bool:
    """Check whether a bare boolean flag (e.g., `--use-rope`) is present in `args`."""
    for i in range(len(args)):
        if args[i] == target:
            return True
    return False


def parse_bool_flag(val: String, flag: String) raises -> Bool:
    """Parse explicit boolean flag values (`1`, `true`, `0`, `false`)."""
    if val == "1" or val == "true":
        return True
    if val == "0" or val == "false":
        return False
    raise Error(flag + ": expected 1|0|true|false, got '" + val + "'")


def next_flag_value(
    args: List[String], mut i: Int, cmd: String
) raises -> Tuple[String, String]:
    """Read `(flag, value)` pair at index `i`, advancing `i` by 2."""
    var flag = args[i]
    if i + 1 >= len(args):
        raise Error(cmd + ": missing value after flag '" + flag + "'")
    var val = args[i + 1]
    i += 2
    return (flag, val)


def load_text_dataset(data_dir: String, split: String) raises -> Dataset:
    """Load `<data_dir>/<split>.bin`, raising an actionable hint if missing."""
    var path = data_dir + "/" + split + ".bin"
    try:
        return Dataset.load(path)
    except e:
        raise Error(
            "Failed to load dataset '"
            + path
            + "': "
            + String(e)
            + ". Prepare it first (e.g. `python3 data/shakespeare_char/prepare.py`)."
        )


def load_char_tokenizer(data_dir: String) raises -> CharTokenizer:
    """Load `<data_dir>/meta.json`, raising an actionable hint if missing."""
    var path = data_dir + "/meta.json"
    try:
        return CharTokenizer.load(path)
    except e:
        raise Error(
            "Failed to load tokenizer metadata '"
            + path
            + "': "
            + String(e)
            + ". Prepare it first (e.g. `python3 data/shakespeare_char/prepare.py`)."
        )


def load_image_dataset(data_dir: String, split: String) raises -> ImageDataset:
    """Load CIFAR-10-style binary images & labels from `<data_dir>/<split>_*.bin`."""
    var img_path = data_dir + "/" + split + "_images.bin"
    var lbl_path = data_dir + "/" + split + "_labels.bin"
    try:
        return ImageDataset.load(img_path, lbl_path, 32, 3)
    except e:
        raise Error(
            "Failed to load image dataset in '"
            + data_dir
            + "' ("
            + split
            + "): "
            + String(e)
            + ". Prepare it first (e.g. `python3 data/cifar10/prepare.py`)."
        )


def log_train_step(
    step: Int,
    max_iters: Int,
    loss: Float32,
    lr: Float32,
    dt_ms: Float64,
    label: String = "loss",
):
    """Print a standardized periodic training step log line."""
    print(
        "step "
        + String(step)
        + "/"
        + String(max_iters)
        + " | "
        + label
        + "="
        + String(loss)
        + " | lr="
        + String(lr)
        + " | "
        + String(Int(dt_ms))
        + " ms"
    )
