import argparse
import json
from collections import Counter

SPECIALS = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]


def tokenize(text: str, lowercase: bool):
    if lowercase:
        text = text.lower()
    return text.split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-vocab", type=int, default=8000)
    ap.add_argument("--min-freq", type=int, default=1)
    ap.add_argument("--lowercase", action="store_true")
    args = ap.parse_args()

    text = open(args.input, "r", encoding="utf-8").read()
    toks = tokenize(text, args.lowercase)
    cnt = Counter(toks)

    words = [w for w, c in cnt.items() if c >= args.min_freq]
    words.sort(key=lambda w: (-cnt[w], w))
    words = words[: max(0, args.max_vocab - len(SPECIALS))]

    itos = SPECIALS + words
    stoi = {w: i for i, w in enumerate(itos)}

    # Legacy aliases for backward compatibility.
    stoi["<pad>"] = stoi["<|pad|>"]
    stoi["<unk>"] = stoi["<|unk|>"]
    stoi["<bos>"] = stoi["<|bos|>"]
    stoi["<eos>"] = stoi["<|eos|>"]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"itos": itos, "stoi": stoi}, f, ensure_ascii=False, indent=2)

    print(f"saved vocab: {args.out}, size={len(itos)}")


if __name__ == "__main__":
    main()
