import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class BaselineConfig:
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    n_layers: int = 6
    vocab_size: int = 32000
    max_len: int = 2048
    dropout: float = 0.1


class BaselineBlock(nn.Module):
    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model,
            num_heads=cfg.n_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.drop(a))
        f = self.ffn(x)
        x = self.norm2(x + self.drop(f))
        return x


class BaselineTransformer(nn.Module):
    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([BaselineBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq, device=device).unsqueeze(0).expand(bsz, seq)
        x = self.tok(input_ids) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        return self.lm_head(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    cfg = BaselineConfig(d_model=256, n_heads=8, d_ff=1024, n_layers=4, vocab_size=10000, max_len=256)
    model = BaselineTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = model(x)
    print("logits:", tuple(y.shape), "params:", count_params(model))
