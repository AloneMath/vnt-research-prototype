import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


@dataclass
class ModelCfg:
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    max_len: int
    dropout: float
    vocab_size: int
    use_rope: bool = False
    use_qk_norm: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.use_rope = cfg.use_rope
        self.use_qk_norm = cfg.use_qk_norm

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def _split_heads(self, x):
        b, t, c = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        b, h, t, d = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, h * d)

    def _rms_norm_last(self, x, eps=1e-6):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    def _apply_rope(self, q, k):
        d = q.size(-1)
        if d % 2 != 0:
            return q, k
        t = q.size(-2)
        device = q.device
        half = d // 2
        pos = torch.arange(t, device=device, dtype=q.dtype)
        freq = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=device, dtype=q.dtype) / half)
        theta = pos[:, None] * freq[None, :]
        cos = torch.cos(theta)[None, None, :, :]
        sin = torch.sin(theta)[None, None, :, :]
        q1, q2 = q[..., :half], q[..., half:]
        k1, k2 = k[..., :half], k[..., half:]
        q_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
        k_rot = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
        return q_rot, k_rot

    def forward(self, x):
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        if self.use_qk_norm:
            q = self._rms_norm_last(q)
            k = self._rms_norm_last(k)
        if self.use_rope:
            q, k = self._apply_rope(q, k)

        scale = 1.0 / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale
        t = x.size(1)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)

        y = att @ v
        y = self._merge_heads(y)
        y = self.o_proj(y)
        y = self.drop(y)
        return y


class Block(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.attn = CausalSelfAttention(cfg)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class DecoderLM(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, ids):
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0).expand(b, t)
        x = self.tok(ids) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.head(x)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _tok_id(stoi, primary, legacy):
    if primary in stoi:
        return stoi[primary]
    return stoi[legacy]


def encode_tokens(tokens, stoi):
    bos = _tok_id(stoi, "<|bos|>", "<bos>")
    eos = _tok_id(stoi, "<|eos|>", "<eos>")
    unk = _tok_id(stoi, "<|unk|>", "<unk>")
    return [bos] + [stoi.get(t, unk) for t in tokens] + [eos]


def build_ids(text, stoi, lowercase=True, split_by_lines=False):
    if lowercase:
        text = text.lower()

    if split_by_lines:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        docs = [ln.split() for ln in lines]
        random.shuffle(docs)
        n = int(0.9 * len(docs))
        train_docs, valid_docs = docs[:n], docs[n:]

        train_ids = []
        valid_ids = []
        for d in train_docs:
            train_ids.extend(encode_tokens(d, stoi))
        for d in valid_docs:
            valid_ids.extend(encode_tokens(d, stoi))
        return train_ids, valid_ids

    toks = text.split()
    ids = encode_tokens(toks, stoi)
    n = int(0.9 * len(ids))
    return ids[:n], ids[n:]


def get_batch(data_ids, seq_len, batch_size, device):
    max_i = len(data_ids) - seq_len - 1
    if max_i <= 0:
        raise ValueError(f"data too short for seq_len={seq_len}")
    ix = torch.randint(0, max_i, (batch_size,))
    x = torch.stack([torch.tensor(data_ids[i:i+seq_len], dtype=torch.long) for i in ix])
    y = torch.stack([torch.tensor(data_ids[i+1:i+seq_len+1], dtype=torch.long) for i in ix])
    return x.to(device), y.to(device)


def cosine_lr(step, total, warmup, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * p))


@torch.no_grad()
def eval_loss(model, valid_ids, seq_len, batch_size, device, iters=30):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(valid_ids, seq_len, batch_size, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    m = sum(losses) / len(losses)
    return m, math.exp(min(20.0, m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pretrain_config.yaml")
    ap.add_argument("--core-threshold", type=float, default=0.256525)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    set_seed(int(cfg["seed"]))
    device = pick_device(cfg.get("device", "auto"))

    vocab = json.load(open(cfg["paths"]["vocab_json"], "r", encoding="utf-8"))
    stoi = vocab["stoi"]
    vocab_size = len(vocab["itos"])

    text = open(cfg["data"]["text_file"], "r", encoding="utf-8").read()
    train_ids, valid_ids = build_ids(
        text,
        stoi,
        lowercase=bool(cfg["data"].get("lowercase", True)),
        split_by_lines=bool(cfg["data"].get("split_by_lines", False)),
    )

    mcfg = cfg["model"]
    model_cfg = ModelCfg(
        d_model=int(mcfg["d_model"]),
        n_heads=int(mcfg["n_heads"]),
        d_ff=int(mcfg["d_ff"]),
        n_layers=int(mcfg["n_layers"]),
        max_len=int(mcfg["max_len"]),
        dropout=float(mcfg["dropout"]),
        vocab_size=vocab_size,
        use_rope=bool(mcfg.get("use_rope", False)),
        use_qk_norm=bool(mcfg.get("use_qk_norm", False)),
    )
    model = DecoderLM(model_cfg).to(device)

    tcfg = cfg["train"]
    total_steps = int(tcfg["total_steps"])
    batch_size = int(tcfg["batch_size"])
    seq_len = int(tcfg["seq_len"])
    grad_accum = int(tcfg.get("grad_accum_steps", 1))
    patience = int(tcfg.get("early_stop_patience", 0))

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        betas=tuple(cfg["optim"]["betas"]),
        eps=float(cfg["optim"]["eps"]),
        weight_decay=float(tcfg["weight_decay"]),
    )

    save_dir = Path(cfg.get("save_dir", "output/pretrain_checkpoints"))
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(cfg["paths"]["train_log_jsonl"])
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = 1e9
    no_improve = 0
    start_time = time.time()

    for step in range(1, total_steps + 1):
        lr = cosine_lr(step, total_steps, int(tcfg["warmup_steps"]), float(tcfg["lr"]), float(tcfg["min_lr"]))
        for pg in optim.param_groups:
            pg["lr"] = lr

        optim.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_ids, seq_len, batch_size, device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / grad_accum
            loss.backward()
            loss_acc += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
        optim.step()

        if step % int(tcfg["log_interval"]) == 0:
            train_loss = loss_acc * grad_accum
            print(f"step={step} train_loss={train_loss:.4f} train_log_ppl={train_loss:.4f} lr={lr:.2e}")

        if step % int(tcfg["eval_interval"]) == 0 or step == total_steps:
            val_loss, val_ppl = eval_loss(model, valid_ids, seq_len, max(2, batch_size // 2), device)
            val_bpb = val_loss / math.log(2.0)
            core = 1.0 / (1.0 + val_bpb)
            elapsed_min = (time.time() - start_time) / 60.0
            print(f"[valid] step={step} loss={val_loss:.4f} ppl={val_ppl:.2f} bpb={val_bpb:.4f} CORE={core:.6f} elapsed_min={elapsed_min:.2f}")

            train_loss = loss_acc * grad_accum
            rec = {
                "step": step,
                "train_loss": float(train_loss),
                "train_log_ppl": float(train_loss),
                "valid_loss": float(val_loss),
                "valid_ppl": float(val_ppl),
                "val_bpb": float(val_bpb),
                "core": float(core),
                "elapsed_min": float(elapsed_min),
                "lr": float(lr),
                "use_rope": model_cfg.use_rope,
                "use_qk_norm": model_cfg.use_qk_norm,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            ckpt = {
                "step": step,
                "config": cfg,
                "model": model.state_dict(),
                "vocab": vocab,
            }
            torch.save(ckpt, save_dir / f"pretrain_step_{step}.pt")

            if val_loss < best_val:
                best_val = val_loss
                no_improve = 0
                torch.save(ckpt, save_dir / "pretrain_best.pt")
            else:
                no_improve += 1

            if core >= args.core_threshold:
                torch.save(ckpt, save_dir / "pretrain_core_target.pt")
                print(f"CORE target reached: CORE={core:.6f} >= {args.core_threshold:.6f}, stopping early.")
                break

            if patience > 0 and no_improve >= patience:
                print(f"early stop: no improvement for {no_improve} eval rounds (patience={patience}).")
                break

    print("pretraining done")


if __name__ == "__main__":
    main()
