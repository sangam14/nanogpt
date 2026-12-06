"""Prepare the TinyShakespeare character-level dataset for nanoGPT in Mojo.

Downloads input.txt (if missing), builds a sorted character vocabulary,
and writes:
  - train.bin (90% of tokens, little-endian uint16)
  - val.bin   (10% of tokens, little-endian uint16)
  - meta.json (vocab_size, itos list, stoi dict)
"""

import json
import os
import urllib.request
import numpy as np


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(out_dir, "input.txt")

    if not os.path.exists(input_path):
        print(f"Downloading TinyShakespeare to {input_path}...")
        urllib.request.urlretrieve(DATA_URL, input_path)

    with open(input_path, "r", encoding="utf-8") as f:
        data = f.read()

    chars = sorted(list(set(data)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}

    n = len(data)
    train_data = data[: int(n * 0.9)]
    val_data = data[int(n * 0.9) :]

    train_ids = np.array([stoi[c] for c in train_data], dtype=np.uint16)
    val_ids = np.array([stoi[c] for c in val_data], dtype=np.uint16)

    train_ids.tofile(os.path.join(out_dir, "train.bin"))
    val_ids.tofile(os.path.join(out_dir, "val.bin"))

    meta = {
        "vocab_size": vocab_size,
        "itos": chars,
        "stoi": stoi,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"vocab_size={vocab_size}, train_tokens={len(train_ids)}, val_tokens={len(val_ids)}")


if __name__ == "__main__":
    main()
