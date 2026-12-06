"""Export HuggingFace GPT-2 weights to the NGPT binary checkpoint format.

Requires: transformers, torch, numpy
Usage:
  python3 scripts/export_gpt2.py --model gpt2 --out gpt2_124m.ckpt
"""

import argparse
import struct
import numpy as np
from transformers import GPT2LMHeadModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HF GPT-2 weights to NGPT format")
    parser.add_argument("--model", type=str, default="gpt2", help="HF model ID (gpt2, gpt2-medium, ...)")
    parser.add_argument("--out", type=str, default="gpt2_124m.ckpt", help="Output NGPT checkpoint path")
    args = parser.parse_args()

    print(f"Loading HuggingFace model '{args.model}'...")
    model = GPT2LMHeadModel.from_pretrained(args.model)
    sd = model.state_dict()
    cfg = model.config

    header = struct.pack(
        "<4siiiiiiififi",
        b"NGPT",
        1,
        cfg.n_positions,
        cfg.vocab_size,
        cfg.n_layer,
        cfg.n_head,
        cfg.n_embd,
        1,  # bias=True
        0.0,  # dropout
        0,  # step
        0.0,  # val_loss
        0,  # reserved
    )

    def write_arr(f, tensor, transpose: bool = False) -> None:
        arr = tensor.detach().cpu().numpy().astype(np.float32)
        if transpose:
            # HF GPT-2 uses Conv1D with shape (in_features, out_features);
            # nanogpt.mojo Linear uses (out_features, in_features) via matmul_nt.
            arr = arr.T.copy()
        f.write(arr.tobytes())

    with open(args.out, "wb") as f:
        f.write(header)
        write_arr(f, sd["transformer.wte.weight"])
        write_arr(f, sd["transformer.wpe.weight"])
        for l in range(cfg.n_layer):
            p = f"transformer.h.{l}"
            write_arr(f, sd[f"{p}.ln_1.weight"])
            write_arr(f, sd[f"{p}.ln_1.bias"])
            write_arr(f, sd[f"{p}.attn.c_attn.weight"], transpose=True)
            write_arr(f, sd[f"{p}.attn.c_attn.bias"])
            write_arr(f, sd[f"{p}.attn.c_proj.weight"], transpose=True)
            write_arr(f, sd[f"{p}.attn.c_proj.bias"])
            write_arr(f, sd[f"{p}.ln_2.weight"])
            write_arr(f, sd[f"{p}.ln_2.bias"])
            write_arr(f, sd[f"{p}.mlp.c_fc.weight"], transpose=True)
            write_arr(f, sd[f"{p}.mlp.c_fc.bias"])
            write_arr(f, sd[f"{p}.mlp.c_proj.weight"], transpose=True)
            write_arr(f, sd[f"{p}.mlp.c_proj.bias"])
        write_arr(f, sd["transformer.ln_f.weight"])
        write_arr(f, sd["transformer.ln_f.bias"])

    print(f"Exported {args.model} to {args.out}")


if __name__ == "__main__":
    main()
