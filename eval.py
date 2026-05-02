import argparse
import math

import torch
import yaml

from baseline_transformer import BaselineConfig, BaselineTransformer
from data import build_dataset
from train import pick_device, tau_schedule


def load_vnt_impl(impl: str):
    if impl == "stable":
        from vnt_transformer_stable import VNTConfig, VNTTransformer
    else:
        from vnt_transformer import VNTConfig, VNTTransformer
    return VNTConfig, VNTTransformer


def eval_split(model_name, model, ds, batch_size, device, tau, split):
    model.eval()
    losses = []
    ntoks = 0
    with torch.no_grad():
        for x, y in ds.make_batches(split=split, batch_size=batch_size, shuffle=False):
            x, y = x.to(device), y.to(device)
            if model_name == "vnt":
                logits, _ = model(x, tau=tau, return_aux=True)
            else:
                logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="mean"
            )
            losses.append(loss.item())
            ntoks += y.numel()

    mean_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(20.0, mean_loss))
    return mean_loss, ppl, ntoks


def build_model(model_name, mcfg, impl):
    if model_name == "vnt":
        VNTConfig, VNTTransformer = load_vnt_impl(impl)
        return VNTTransformer(VNTConfig(**mcfg))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="output/config.yaml")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--split", type=str, default="test", choices=["valid", "test"])
    ap.add_argument("--impl", type=str, default="stable", choices=["stable", "experimental"])
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = pick_device(cfg.get("device", "auto"))
    ds, vocab = build_dataset(cfg)

    ckpt = torch.load(args.ckpt, map_location=device)
    model_name = ckpt.get("model_name", "vnt")
    impl = ckpt.get("impl", args.impl)

    mcfg = cfg["model"]
    mcfg["vocab_size"] = len(vocab.itos)
    model = build_model(model_name, mcfg, impl).to(device)
    model.load_state_dict(ckpt["model"], strict=True)

    tau = tau_schedule(
        step=int(ckpt.get("step", cfg["train"]["total_steps"])),
        total=int(cfg["train"]["total_steps"]),
        start=float(cfg["train"].get("tau_start", 1.0)),
        end=float(cfg["train"].get("tau_end", 0.5)),
    )

    loss, ppl, ntoks = eval_split(model_name, model, ds, int(cfg["train"]["batch_size"]), device, tau, args.split)
    print(f"model={model_name} impl={impl} split={args.split} loss={loss:.4f} ppl={ppl:.2f} tokens={ntoks}")


if __name__ == "__main__":
    main()
