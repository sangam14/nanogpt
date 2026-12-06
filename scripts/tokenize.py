"""Offline GPT-2 BPE encode/decode helper for sample.mojo.

Usage:
  python3 scripts/tokenize.py --encode "Hello world"
  python3 scripts/tokenize.py --decode "15496 995"
"""

import argparse
import tiktoken


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-2 BPE tokenizer helper")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--encode", type=str, help="Text prompt to encode to token IDs")
    group.add_argument("--decode", type=str, help="Space-separated token IDs to decode")
    args = parser.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    if args.encode is not None:
        ids = enc.encode_ordinary(args.encode)
        print(" ".join(str(i) for i in ids))
    else:
        ids = [int(tok) for tok in args.decode.strip().split() if tok]
        print(enc.decode(ids))


if __name__ == "__main__":
    main()
