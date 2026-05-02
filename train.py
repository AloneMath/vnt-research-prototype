import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
import yaml

from baseline_transformer import BaselineConfig, BaselineTransformer, count_params
from data import build_dataset


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def linear_warmup_cosine(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * cosine


def tau_schedule(step: int, total: int, start: float, end: float) -> float:
    ratio = min(1.0, step / max(1, total))
    return start + (end - start) * ratio


def estimate_budget_loss(model) -> torch.Tensor:
    if hasattr(model, "memory"):
        return model.memory.mem.abs().mean()
    return torch.tensor(0.0, device=next(model.parameters()).device)


def estimate_flops_per_step(model_name: str, cfg_model: Dict, batch: int, seq: int, avg_micro_steps: float = 1.0) -> float:
    d = float(cfg_model["d_model"])
    l = float(cfg_model["n_layers"])
    ff = float(cfg_model["d_ff"])
    attn = 4.0 * d * d + 2.0 * seq * d
    ffn = 2.0 * d * ff
    base = (attn + ffn) * seq * batch * l
    return base * avg_micro_steps if model_name == "vnt" else base


def summarize_vnt_aux(aux: Dict) -> Dict[str, float]:
    block_stats = aux["block_stats"]
    executed_steps = aux["executed_steps"]

    op_acc = None
    rg = 0.0
    wg = 0.0
    sp = 0.0
    n = 0

    for block in block_stats:
        for st in block:
            v = st["op_probs_mean"].float().cpu()
            op_acc = v if op_acc is None else (op_acc + v)
            rg += float(st["read_gate_mean"].item())
            wg += float(st["write_gate_mean"].item())
            sp += float(st["stop_prob_mean"].item())
            n += 1

    if n == 0:
        return {"avg_micro_steps": 0.0, "op0": 0.0, "op1": 0.0, "op2": 0.0, "read_gate": 0.0, "write_gate": 0.0, "stop_prob": 0.0}

    op_acc = op_acc / n
    avg_micro_steps = float(sum(executed_steps)) / max(1, len(executed_steps))
    return {
        "avg_micro_steps": avg_micro_steps,
        "op0": float(op_acc[0].item()),
        "op1": float(op_acc[1].item()),
        "op2": float(op_acc[2].item()),
        "read_gate": rg / n,
        "write_gate": wg / n,
        "stop_prob": sp / n,
    }


def evaluate(model_name: str, model, ds, batch_size: int, device: torch.device, tau: float, split: str = "valid") -> Dict[str, float]:
    model.eval()
    losses = []
    ntoks = 0
    micro_steps = []

    with torch.no_grad():
        for x, y in ds.make_batches(split=split, batch_size=batch_size, shuffle=False):
            x, y = x.to(device), y.to(device)
            if model_name == "vnt":
                logits, aux = model(x, tau=tau, return_aux=True)
                micro_steps.append(float(sum(aux["executed_steps"])) / max(1, len(aux["executed_steps"])))
            else:
                logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="mean")
            losses.append(loss.item())
            ntoks += y.numel()

    mean_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(20.0, mean_loss))
    out = {"loss": mean_loss, "ppl": ppl, "tokens": ntoks}
    if micro_steps:
        out["avg_micro_steps"] = sum(micro_steps) / len(micro_steps)
    return out


def load_vnt_impl(impl: str):
    if impl == "stable":
        from vnt_transformer_stable import VNTConfig, VNTTransformer
    else:
        from vnt_transformer import VNTConfig, VNTTransformer
    return VNTConfig, VNTTransformer


def build_model(model_name: str, mcfg: Dict, impl: str):
    if model_name == "vnt":
        VNTConfig, VNTTransformer = load_vnt_impl(impl)
        return VNTTransformer(VNTConfig(**mcfg))
    if model_name == "baseline":
        bcfg = BaselineConfig(
            d_model=mcfg["d_model"],
            n_heads=mcfg["n_heads"],
            d_ff=mcfg["d_ff"],
            n_layers=mcfg["n_layers"],
            vocab_size=mcfg["vocab_size"],
            max_len=mcfg["max_len"],
            dropout=mcfg.get("dropout", 0.1),
        )
        return BaselineTransformer(bcfg)
    raise ValueError(f"unknown model: {model_name}")


def auto_align_vnt_to_baseline_params(mcfg: Dict, impl: str, tolerance_ratio: float = 0.02) -> Dict:
    baseline_cfg = BaselineConfig(
        d_model=mcfg["d_model"],
        n_heads=mcfg["n_heads"],
        d_ff=mcfg["d_ff"],
        n_layers=mcfg["n_layers"],
        vocab_size=mcfg["vocab_size"],
        max_len=mcfg["max_len"],
        dropout=mcfg.get("dropout", 0.1),
    )
    baseline_model = BaselineTransformer(baseline_cfg)
    baseline_params = count_params(baseline_model)

    VNTConfig, VNTTransformer = load_vnt_impl(impl)
    trial = dict(mcfg)
    for d_ff in range(int(mcfg["d_ff"]), 127, -32):
        trial["d_ff"] = d_ff
        trial_model = VNTTransformer(VNTConfig(**trial))
        trial_params = count_params(trial_model)
        ratio = abs(trial_params - baseline_params) / max(1, baseline_params)
        if ratio <= tolerance_ratio:
            return trial
    return trial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="output/config.yaml")
    ap.add_argument("--model", type=str, default="vnt", choices=["vnt", "baseline"])
    ap.add_argument("--impl", type=str, default="stable", choices=["stable", "experimental"])
    ap.add_argument("--target-valid-ppl", type=float, default=None)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg.get("seed", 42)))
    device = pick_device(cfg.get("device", "auto"))
    ds, vocab = build_dataset(cfg)

    mcfg = cfg["model"]
    mcfg["vocab_size"] = len(vocab.itos)
    exp_cfg = cfg.get("experiment", {})
    if args.model == "vnt" and bool(exp_cfg.get("auto_align_params", True)):
        mcfg = auto_align_vnt_to_baseline_params(mcfg, args.impl, tolerance_ratio=float(exp_cfg.get("align_tolerance_ratio", 0.02)))
        print(f"auto-aligned vnt d_ff={mcfg['d_ff']}")

    model = build_model(args.model, mcfg, args.impl).to(device)

    tcfg = cfg["train"]
    ocfg = cfg["optim"]
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        betas=tuple(ocfg.get("betas", [0.9, 0.95])),
        eps=float(ocfg.get("eps", 1e-8)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )

    total_steps = int(tcfg["total_steps"])
    log_interval = int(tcfg["log_interval"])
    eval_interval = int(tcfg["eval_interval"])
    batch_size = int(tcfg["batch_size"])

    save_dir = Path(cfg.get("save_dir", "output/checkpoints"))
    save_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = Path("output/logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path("output/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"{args.model}_{args.impl}"
    train_log_path = logs_dir / f"{run_name}_train_metrics.jsonl"
    eval_log_path = logs_dir / f"{run_name}_eval_metrics.jsonl"

    train_iter = ds.make_batches("train", batch_size=batch_size, shuffle=True)
    param_count = count_params(model)
    print(f"model={args.model} impl={args.impl} params={param_count}")

    cumulative_flops = 0.0
    best_valid_ppl = float("inf")
    best_valid_step = 0
    best_valid_cum_flops = 0.0
    reached_target = False

    model.train()
    for step in range(1, total_steps + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = ds.make_batches("train", batch_size=batch_size, shuffle=True)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        lr = linear_warmup_cosine(step, total_steps, int(tcfg.get("warmup_steps", 100)), float(tcfg["lr"]))
        for pg in optim.param_groups:
            pg["lr"] = lr

        tau = tau_schedule(step, total_steps, float(tcfg.get("tau_start", 1.0)), float(tcfg.get("tau_end", 0.5)))

        if args.model == "vnt":
            logits, aux = model(x, tau=tau, return_aux=True)
            aux_summary = summarize_vnt_aux(aux)
            avg_micro_steps = aux_summary["avg_micro_steps"]
        else:
            logits = model(x)
            aux_summary = {}
            avg_micro_steps = 1.0

        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        budget = estimate_budget_loss(model)

        budget_weight = float(tcfg.get("budget_weight", 0.01))
        if args.model == "vnt":
            budget_weight = float(tcfg.get("vnt_budget_weight", budget_weight))
        loss = ce + budget_weight * budget

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
        optim.step()

        flops = estimate_flops_per_step(args.model, mcfg, batch=x.size(0), seq=x.size(1), avg_micro_steps=avg_micro_steps)
        cumulative_flops += flops

        rec = {
            "step": step,
            "model": args.model,
            "impl": args.impl,
            "lr": lr,
            "tau": tau,
            "loss": float(loss.item()),
            "ce": float(ce.item()),
            "ppl": float(math.exp(min(20.0, ce.item()))),
            "params": int(param_count),
            "approx_flops": float(flops),
            "cumulative_flops": float(cumulative_flops),
            "tokens": int(x.numel()),
        }
        rec.update(aux_summary)
        with open(train_log_path, "a", encoding="utf-8") as wf:
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if step % log_interval == 0:
            msg = (
                f"step={step} model={args.model} impl={args.impl} lr={lr:.2e} tau={tau:.3f} "
                f"loss={loss.item():.4f} ce={ce.item():.4f} ppl={rec['ppl']:.2f} flops~={flops:.2e} "
                f"cum_flops~={cumulative_flops:.2e}"
            )
            if args.model == "vnt":
                msg += f" ms={avg_micro_steps:.2f}"
            print(msg)

        if step % eval_interval == 0 or step == total_steps:
            metrics = evaluate(args.model, model, ds, batch_size=batch_size, device=device, tau=tau, split="valid")
            valid_ppl = float(metrics["ppl"])
            print(f"[valid] step={step} model={args.model} impl={args.impl} loss={metrics['loss']:.4f} ppl={valid_ppl:.2f}")

            eval_rec = {
                "step": step,
                "valid_ppl": valid_ppl,
                "valid_loss": float(metrics["loss"]),
                "cumulative_flops": float(cumulative_flops),
                "model": args.model,
                "impl": args.impl,
                "avg_micro_steps": float(metrics.get("avg_micro_steps", 1.0)),
            }
            with open(eval_log_path, "a", encoding="utf-8") as wf:
                wf.write(json.dumps(eval_rec, ensure_ascii=False) + "\n")

            if valid_ppl < best_valid_ppl:
                best_valid_ppl = valid_ppl
                best_valid_step = step
                best_valid_cum_flops = cumulative_flops

            ckpt = {
                "step": step,
                "config": cfg,
                "model_name": args.model,
                "impl": args.impl,
                "model": model.state_dict(),
                "optimizer": optim.state_dict(),
                "vocab": vocab.itos,
                "params": param_count,
                "cumulative_flops": cumulative_flops,
            }
            torch.save(ckpt, save_dir / f"{run_name}_step_{step}.pt")

            if args.target_valid_ppl is not None and valid_ppl <= args.target_valid_ppl:
                reached_target = True
                print(f"target reached: valid_ppl={valid_ppl:.4f} <= {args.target_valid_ppl:.4f}, early stopping.")
                break

    summary = {
        "run": run_name,
        "model": args.model,
        "impl": args.impl,
        "params": int(param_count),
        "best_valid_ppl": float(best_valid_ppl),
        "best_valid_step": int(best_valid_step),
        "best_valid_cumulative_flops": float(best_valid_cum_flops),
        "final_step": int(step),
        "final_cumulative_flops": float(cumulative_flops),
        "target_valid_ppl": args.target_valid_ppl,
        "target_reached": reached_target,
        "train_log_path": str(train_log_path),
        "eval_log_path": str(eval_log_path),
    }
    with open(reports_dir / f"{run_name}_summary.json", "w", encoding="utf-8") as wf:
        json.dump(summary, wf, ensure_ascii=False, indent=2)

    print("training done")


if __name__ == "__main__":
    main()
