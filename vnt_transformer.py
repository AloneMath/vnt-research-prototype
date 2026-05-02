import math
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VNTConfig:
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    n_layers: int = 6
    vocab_size: int = 32000
    max_len: int = 2048
    memory_slots: int = 128
    micro_steps: int = 2
    n_ops: int = 3
    dropout: float = 0.1
    stop_threshold: float = 0.85
    confidence_stop_threshold: float = 0.90


class ExternalMemory(nn.Module):
    def __init__(self, slots: int, d_model: int):
        super().__init__()
        self.slots = slots
        self.d_model = d_model
        self.register_buffer("mem", torch.zeros(1, slots, d_model))
        self.key_proj = nn.Linear(d_model, d_model)
        self.val_proj = nn.Linear(d_model, d_model)

    def reset(self, batch_size: int, device: torch.device):
        self.mem = torch.zeros(batch_size, self.slots, self.d_model, device=device)

    def read(self, q: torch.Tensor, read_gate: torch.Tensor) -> torch.Tensor:
        k = self.key_proj(self.mem)
        v = self.val_proj(self.mem)
        attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.size(-1))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        return read_gate * out

    def write(self, x: torch.Tensor, write_gate: torch.Tensor):
        update = x.mean(dim=1, keepdim=True).repeat(1, self.slots, 1)
        self.mem = (1.0 - write_gate) * self.mem + write_gate * update


class ALUOps(nn.Module):
    def __init__(self, cfg: VNTConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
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

    def run(self, x: torch.Tensor, op_probs: torch.Tensor, mem_read: torch.Tensor) -> torch.Tensor:
        a_out, _ = self.self_attn(x, x, x, need_weights=False)
        f_out = self.ffn(x)
        m_out = mem_read
        all_ops = torch.stack([a_out, f_out, m_out], dim=2)
        return (all_ops * op_probs.unsqueeze(-1)).sum(dim=2)


class Controller(nn.Module):
    def __init__(self, d_model: int, n_ops: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_ops + 3),
        )

    def forward(self, x: torch.Tensor, mem_summary: torch.Tensor, tau: float = 1.0):
        m = mem_summary.unsqueeze(1).expand_as(x)
        z = torch.cat([x, m], dim=-1)
        logits = self.net(z)

        op_logits = logits[..., :-3]
        op_probs = F.gumbel_softmax(op_logits, tau=tau, hard=False, dim=-1)
        read_gate = torch.sigmoid(logits[..., -3:-2])
        write_gate = torch.sigmoid(logits[..., -2:-1]).mean(dim=1, keepdim=True)
        stop_prob = torch.sigmoid(logits[..., -1:]).mean(dim=(1, 2), keepdim=True)
        return op_probs, read_gate, write_gate, stop_prob


class VNTBlock(nn.Module):
    def __init__(self, cfg: VNTConfig):
        super().__init__()
        self.cfg = cfg
        self.controller = Controller(cfg.d_model, cfg.n_ops)
        self.alu = ALUOps(cfg)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, memory: ExternalMemory, tau: float = 1.0, token_confidence: torch.Tensor = None):
        stats: List[Dict[str, torch.Tensor]] = []
        executed_steps = 0
        for _ in range(self.cfg.micro_steps):
            executed_steps += 1
            mem_summary = memory.mem.mean(dim=1)
            op_probs, read_gate, write_gate, stop_prob = self.controller(x, mem_summary, tau=tau)
            mem_read = memory.read(x, read_gate)
            alu_out = self.alu.run(x, op_probs, mem_read)
            x = self.norm(x + self.dropout(alu_out))
            memory.write(x, write_gate)

            stats.append(
                {
                    "op_probs_mean": op_probs.mean(dim=(0, 1)).detach(),
                    "read_gate_mean": read_gate.mean().detach(),
                    "write_gate_mean": write_gate.mean().detach(),
                    "stop_prob_mean": stop_prob.mean().detach(),
                }
            )
            stop_by_gate = float(stop_prob.mean().item()) > self.cfg.stop_threshold
            stop_by_conf = False
            if token_confidence is not None:
                stop_by_conf = float(token_confidence.mean().item()) > self.cfg.confidence_stop_threshold
            if stop_by_gate or stop_by_conf:
                break
        return x, stats, executed_steps


class VNTTransformer(nn.Module):
    def __init__(self, cfg: VNTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([VNTBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.memory = ExternalMemory(cfg.memory_slots, cfg.d_model)

    def forward(self, input_ids: torch.Tensor, tau: float = 1.0, return_aux: bool = False):
        bsz, seq = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq, device=device).unsqueeze(0).expand(bsz, seq)
        x = self.tok(input_ids) + self.pos(pos)

        self.memory.reset(batch_size=bsz, device=device)
        block_stats: List[List[Dict[str, torch.Tensor]]] = []
        executed_steps: List[int] = []
        for blk in self.blocks:
            token_conf = F.softmax(self.lm_head(self.final_norm(x)), dim=-1).amax(dim=-1, keepdim=True).detach()
            x, stats, n_steps = blk(x, self.memory, tau=tau, token_confidence=token_conf)
            block_stats.append(stats)
            executed_steps.append(n_steps)

        x = self.final_norm(x)
        logits = self.lm_head(x)
        if not return_aux:
            return logits
        return logits, {"block_stats": block_stats, "executed_steps": executed_steps}


if __name__ == "__main__":
    cfg = VNTConfig(d_model=256, n_heads=8, d_ff=1024, n_layers=4, vocab_size=10000, max_len=256, memory_slots=64, micro_steps=3)
    model = VNTTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, aux = model(x, tau=0.8, return_aux=True)
    print("logits:", tuple(logits.shape), "steps:", aux["executed_steps"])
