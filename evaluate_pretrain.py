import argparse
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x


class DecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_len, dropout):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids):
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0).expand(b, t)
        x = self.tok(ids) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.head(x)


def _tok_id(stoi, primary, legacy):
    if primary in stoi:
        return stoi[primary]
    return stoi[legacy]


def encode(text, stoi, lowercase=True):
    if lowercase:
        text = text.lower()
    bos = _tok_id(stoi, "<|bos|>", "<bos>")
    eos = _tok_id(stoi, "<|eos|>", "<eos>")
    unk = _tok_id(stoi, "<|unk|>", "<unk>")
    return [bos] + [stoi.get(t, unk) for t in text.split()] + [eos]


def get_batch(ids, seq_len, batch_size, device):
    max_i = len(ids) - seq_len - 1
    ix = torch.randint(0, max_i, (batch_size,))
    x = torch.stack([torch.tensor(ids[i:i+seq_len], dtype=torch.long) for i in ix])
    y = torch.stack([torch.tensor(ids[i+1:i+seq_len+1], dtype=torch.long) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_ckpt(ckpt_path, text_path, seq_len=256, iters=50, batch_size=4, device='auto'):
    device = 'cuda' if (device == 'auto' and torch.cuda.is_available()) else ('cpu' if device == 'auto' else device)
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg = ckpt['config']
    mcfg = cfg['model']
    vocab = ckpt['vocab']
    stoi = vocab['stoi']

    model = DecoderLM(
        vocab_size=len(vocab['itos']),
        d_model=int(mcfg['d_model']),
        n_heads=int(mcfg['n_heads']),
        d_ff=int(mcfg['d_ff']),
        n_layers=int(mcfg['n_layers']),
        max_len=int(mcfg['max_len']),
        dropout=float(mcfg['dropout']),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    text = open(text_path, 'r', encoding='utf-8').read()
    ids = encode(text, stoi, lowercase=bool(cfg['data'].get('lowercase', True)))
    n = int(0.9 * len(ids))
    valid_ids = ids[n:]

    losses = []
    for _ in range(iters):
        x, y = get_batch(valid_ids, seq_len, batch_size, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())

    m = sum(losses) / len(losses)
    val_bpb = m / math.log(2.0)
    core = 1.0 / (1.0 + val_bpb)
    print(f"valid_loss={m:.4f} valid_ppl={math.exp(min(20.0,m)):.2f} val_bpb={val_bpb:.4f} CORE={core:.6f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--text', default='./input.txt')
    ap.add_argument('--seq-len', type=int, default=256)
    ap.add_argument('--iters', type=int, default=50)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()
    eval_ckpt(args.ckpt, args.text, args.seq_len, args.iters, args.batch_size, args.device)

