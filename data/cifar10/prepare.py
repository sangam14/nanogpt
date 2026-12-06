"""Prepare HuggingFace CIFAR-10 (`uoft-cs/cifar10`) for ViT in Mojo.

Writes:
  - train_images.bin (50000 x 32 x 32 x 3 uint8)
  - train_labels.bin (50000 uint8)
  - test_images.bin  (10000 x 32 x 32 x 3 uint8)
  - test_labels.bin  (10000 uint8)
"""

import os
import numpy as np
from datasets import load_dataset


def _export_split(ds_split, img_path: str, lbl_path: str) -> None:
    imgs = np.stack([np.asarray(row["img"], dtype=np.uint8) for row in ds_split], axis=0)
    lbls = np.array([int(row["label"]) for row in ds_split], dtype=np.uint8)
    imgs.tofile(img_path)
    lbls.tofile(lbl_path)
    print(f"Wrote {img_path} shape={imgs.shape}, {lbl_path} shape={lbls.shape}")


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("Loading HuggingFace dataset 'uoft-cs/cifar10'...")
    ds = load_dataset("uoft-cs/cifar10")
    _export_split(
        ds["train"],
        os.path.join(out_dir, "train_images.bin"),
        os.path.join(out_dir, "train_labels.bin"),
    )
    _export_split(
        ds["test"],
        os.path.join(out_dir, "test_images.bin"),
        os.path.join(out_dir, "test_labels.bin"),
    )


if __name__ == "__main__":
    main()
