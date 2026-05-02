import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


def run_cmd(cmd, cwd):
    print("[run]", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}")


def write_yaml(path: Path, obj):
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=False, sort_keys=False)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=str, default="128,256,512,1024")
    ap.add_argument("--baseline-config", type=str, default="config_longctx_baseline.yaml")
    ap.add_argument("--vnt-config", type=str, default="config_longctx_vnt_stable.yaml")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--python", type=str, default=sys.executable)
    args = ap.parse_args()

    cwd = Path(__file__).resolve().parent
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]

    bcfg = yaml.safe_load((cwd / args.baseline_config).read_text(encoding="utf-8"))
    vcfg = yaml.safe_load((cwd / args.vnt_config).read_text(encoding="utf-8"))

    out_rows = []

    with TemporaryDirectory() as td:
        tdp = Path(td)
        for L in lengths:
            print(f"\n=== context length {L} ===")

            b = dict(bcfg)
            b["model"] = dict(bcfg["model"])
            b["train"] = dict(bcfg["train"])
            b["model"]["max_len"] = L
            b["train"]["seq_len"] = L
            b["train"]["total_steps"] = args.steps
            b["exp_name"] = f"longctx_baseline_{L}"

            v = dict(vcfg)
            v["model"] = dict(vcfg["model"])
            v["train"] = dict(vcfg["train"])
            v["model"]["max_len"] = L
            v["train"]["seq_len"] = L
            v["train"]["total_steps"] = args.steps
            v["exp_name"] = f"longctx_vnt_stable_{L}"

            bpath = tdp / f"baseline_{L}.yaml"
            vpath = tdp / f"vnt_{L}.yaml"
            write_yaml(bpath, b)
            write_yaml(vpath, v)

            run_cmd([args.python, "train.py", "--config", str(bpath), "--model", "baseline", "--impl", "stable"], cwd)
            run_cmd([args.python, "train.py", "--config", str(vpath), "--model", "vnt", "--impl", "stable"], cwd)

            bsum_path = cwd / "output" / "reports" / "baseline_stable_summary.json"
            vsum_path = cwd / "output" / "reports" / "vnt_stable_summary.json"
            bsum = read_json(bsum_path)
            vsum = read_json(vsum_path)

            out_rows.append(
                {
                    "context_len": L,
                    "baseline_best_valid_ppl": bsum.get("best_valid_ppl"),
                    "baseline_best_valid_cum_flops": bsum.get("best_valid_cumulative_flops"),
                    "vnt_best_valid_ppl": vsum.get("best_valid_ppl"),
                    "vnt_best_valid_cum_flops": vsum.get("best_valid_cumulative_flops"),
                    "vnt_minus_baseline_ppl": float(vsum.get("best_valid_ppl", 1e9)) - float(bsum.get("best_valid_ppl", 1e9)),
                    "vnt_minus_baseline_flops": float(vsum.get("best_valid_cumulative_flops", 1e99)) - float(bsum.get("best_valid_cumulative_flops", 1e99)),
                }
            )

    reports = cwd / "output" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "longctx_sweep.csv"
    json_path = reports / "longctx_sweep.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else [])
        writer.writeheader()
        writer.writerows(out_rows)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
