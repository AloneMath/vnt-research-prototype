import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional


def read_jsonl(path: Path) -> List[Dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def safe_mean(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return sum(vals) / len(vals)


def summarize(rows: List[Dict]) -> Dict:
    if not rows:
        return {
            "steps": 0,
            "last_step": None,
            "last_ppl": None,
            "best_ppl": None,
            "avg_flops": None,
            "avg_ms": None,
            "last_ms": None,
        }

    rows_sorted = sorted(rows, key=lambda r: int(r.get("step", 0)))
    ppl_vals = [float(r["ppl"]) for r in rows_sorted if "ppl" in r]
    flops_vals = [float(r["approx_flops"]) for r in rows_sorted if "approx_flops" in r]
    ms_vals = [float(r["avg_micro_steps"]) for r in rows_sorted if "avg_micro_steps" in r]

    last = rows_sorted[-1]
    return {
        "steps": len(rows_sorted),
        "last_step": int(last.get("step", 0)),
        "last_ppl": float(last["ppl"]) if "ppl" in last else None,
        "best_ppl": min(ppl_vals) if ppl_vals else None,
        "avg_flops": safe_mean(flops_vals),
        "avg_ms": safe_mean(ms_vals),
        "last_ms": float(last["avg_micro_steps"]) if "avg_micro_steps" in last else None,
    }


def fmt(x, sci: bool = False):
    if x is None:
        return "-"
    if sci:
        return f"{x:.2e}"
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def print_summary(name: str, s: Dict):
    print(f"[{name}]")
    print(f"  steps       : {s['steps']}")
    print(f"  last_step   : {fmt(s['last_step'])}")
    print(f"  last_ppl    : {fmt(s['last_ppl'])}")
    print(f"  best_ppl    : {fmt(s['best_ppl'])}")
    print(f"  avg_flops   : {fmt(s['avg_flops'], sci=True)}")
    print(f"  avg_ms      : {fmt(s['avg_ms'])}")
    print(f"  last_ms     : {fmt(s['last_ms'])}")


def compare(stable: Dict, exp: Dict):
    print("\n[delta experimental - stable]")
    def d(a, b):
        if a is None or b is None:
            return None
        return a - b

    dppl = d(exp.get("last_ppl"), stable.get("last_ppl"))
    dflops = d(exp.get("avg_flops"), stable.get("avg_flops"))
    dms = d(exp.get("avg_ms"), stable.get("avg_ms"))

    print(f"  Δlast_ppl   : {fmt(dppl)}")
    print(f"  Δavg_flops  : {fmt(dflops, sci=True)}")
    print(f"  Δavg_ms     : {fmt(dms)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stable-log", type=str, default="output/logs/vnt_stable_train_metrics.jsonl")
    ap.add_argument("--exp-log", type=str, default="output/logs/vnt_experimental_train_metrics.jsonl")
    args = ap.parse_args()

    stable_rows = read_jsonl(Path(args.stable_log))
    exp_rows = read_jsonl(Path(args.exp_log))

    stable_sum = summarize(stable_rows)
    exp_sum = summarize(exp_rows)

    print_summary("stable", stable_sum)
    print_summary("experimental", exp_sum)
    compare(stable_sum, exp_sum)
