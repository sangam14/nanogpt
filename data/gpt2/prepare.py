"""Prepare TinyShakespeare (or any text file) with GPT-2 BPE tokenization.

Requires: tiktoken, numpy
Writes train.bin and val.bin as little-endian uint16 token IDs.
"""

import argparse
import os
import urllib.request
import numpy as np
import tiktoken


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GPT-2 BPE binary dataset")
    parser.add_argument("--input", type=str, default=None, help="Optional path to input .txt")
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = args.input or os.path.join(out_dir, "input.txt")
    if not os.path.exists(input_path):
        print(f"Downloading TinyShakespeare to {input_path}...")
        urllib.request.urlretrieve(DATA_URL, input_path)

    with open(input_path, "r", encoding="utf-8") as f:
        data = f.read()

    n = len(data)
    train_data = data[: int(n * 0.9)]
    val_data = data[int(n * 0.9) :]

    enc = tiktoken.get_encoding("gpt2")
    train_ids = np.array(enc.encode_ordinary(train_data), dtype=np.uint16)
    val_ids = np.array(enc.encode_ordinary(val_data), dtype=np.uint16)

    train_ids.tofile(os.path.join(out_dir, "train.bin"))
    val_ids.tofile(os.path.join(out_dir, "val.bin"))
    print(f"train_tokens={len(train_ids)}, val_tokens={len(val_ids)}")


if __name__ == "__main__":
    main()
