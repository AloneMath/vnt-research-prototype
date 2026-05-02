import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
EOS = "<eos>"


@dataclass
class Vocab:
    stoi: Dict[str, int]
    itos: List[str]

    def encode(self, tokens: List[str]) -> List[int]:
        unk_id = self.stoi[UNK]
        return [self.stoi.get(t, unk_id) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.itos[i] for i in ids]


class TextDataset:
    def __init__(self, train_ids: List[int], valid_ids: List[int], test_ids: List[int], seq_len: int):
        self.train_ids = train_ids
        self.valid_ids = valid_ids
        self.test_ids = test_ids
        self.seq_len = seq_len

    @staticmethod
    def _chunk_stream(ids: List[int], seq_len: int) -> List[Tuple[List[int], List[int]]]:
        pairs = []
        for i in range(0, max(0, len(ids) - seq_len - 1), seq_len):
            x = ids[i : i + seq_len]
            y = ids[i + 1 : i + seq_len + 1]
            if len(x) == seq_len and len(y) == seq_len:
                pairs.append((x, y))
        return pairs

    def make_batches(self, split: str, batch_size: int, shuffle: bool = True):
        if split == "train":
            ids = self.train_ids
        elif split in ("valid", "validation"):
            ids = self.valid_ids
        else:
            ids = self.test_ids

        samples = self._chunk_stream(ids, self.seq_len)
        if shuffle:
            random.shuffle(samples)

        for i in range(0, len(samples), batch_size):
            batch = samples[i : i + batch_size]
            if not batch:
                continue
            x = torch.tensor([b[0] for b in batch], dtype=torch.long)
            y = torch.tensor([b[1] for b in batch], dtype=torch.long)
            yield x, y


def tokenize(text: str, lowercase: bool = True) -> List[str]:
    if lowercase:
        text = text.lower()
    return text.strip().split()


def build_vocab(tokens: List[str], min_freq: int = 2, max_vocab: int = 5000) -> Vocab:
    counter = Counter(tokens)
    specials = [PAD, UNK, BOS, EOS]

    words = [w for w, c in counter.items() if c >= min_freq]
    words = sorted(words, key=lambda w: (-counter[w], w))
    words = words[: max(0, max_vocab - len(specials))]

    itos = specials + words
    stoi = {w: i for i, w in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos)


def _load_hf_split(dataset_name: str, subset: str, split: str) -> str:
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError(
            "需要安装 datasets 库，或改用本地 text_file。安装: pip install datasets"
        ) from exc

    ds = load_dataset(dataset_name, subset, split=split)
    if "text" not in ds.column_names:
        raise ValueError("数据集中未找到 text 列")
    return "\n".join(ds["text"])


def load_texts(cfg_data: Dict) -> Tuple[str, str, str]:
    text_file = cfg_data.get("text_file", "")
    if text_file:
        with open(text_file, "r", encoding="utf-8") as f:
            full = f.read()
        n = len(full)
        return full[: int(0.9 * n)], full[int(0.9 * n) : int(0.95 * n)], full[int(0.95 * n) :]

    dataset_name = cfg_data.get("dataset", "wikitext")
    subset = cfg_data.get("subset", "wikitext-2-raw-v1")
    tr = _load_hf_split(dataset_name, subset, cfg_data.get("split_train", "train"))
    va = _load_hf_split(dataset_name, subset, cfg_data.get("split_valid", "validation"))
    te = _load_hf_split(dataset_name, subset, cfg_data.get("split_test", "test"))
    return tr, va, te


def build_dataset(cfg: Dict) -> Tuple[TextDataset, Vocab]:
    data_cfg = cfg["data"]
    train_text, valid_text, test_text = load_texts(data_cfg)

    lower = data_cfg.get("lowercase", True)
    train_toks = [BOS] + tokenize(train_text, lower) + [EOS]
    valid_toks = [BOS] + tokenize(valid_text, lower) + [EOS]
    test_toks = [BOS] + tokenize(test_text, lower) + [EOS]

    vocab = build_vocab(
        train_toks,
        min_freq=int(data_cfg.get("min_freq", 2)),
        max_vocab=int(cfg["model"].get("vocab_size", data_cfg.get("max_vocab", 5000))),
    )

    train_ids = vocab.encode(train_toks)
    valid_ids = vocab.encode(valid_toks)
    test_ids = vocab.encode(test_toks)

    seq_len = int(cfg["train"]["seq_len"])
    ds = TextDataset(train_ids, valid_ids, test_ids, seq_len=seq_len)
    return ds, vocab
