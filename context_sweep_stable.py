import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, cwd):
    print("[run]", " ".join(cmd))
    p = subprocess.run(cmd, cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}")


def load_summary(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=str, default="128,256,512")
    ap.add_argument("--python", type=str, default=sys.executable)
    args = ap.parse_args()

    cwd = Path(__file__).resolve().parent
    reports = cwd / "output" / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    rows = []

    for L in lengths:
        bcfg = f"config_longctx_stable_baseline_{L}.yaml"
        vcfg = f"config_longctx_stable_vnt_{L}.yaml"

        print(f"\n=== stable long-context length {L} ===")
        run_cmd([args.python, "train.py", "--config", bcfg, "--model", "baseline", "--impl", "stable"], cwd)
        run_cmd([args.python, "train.py", "--config", vcfg, "--model", "vnt", "--impl", "stable"], cwd)

        bsum = load_summary(cwd / "output" / "reports" / "baseline_stable_summary.json")
        vsum = load_summary(cwd / "output" / "reports" / "vnt_stable_summary.json")
        if not bsum or not vsum:
            continue

        rows.append(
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

    csv_path = reports / "longctx_sweep_stable.csv"
    json_path = reports / "longctx_sweep_stable.json"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
