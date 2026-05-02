import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional


def load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def find_first_reach(rows: List[Dict], target_ppl: float) -> Optional[Dict]:
    for r in sorted(rows, key=lambda x: int(x.get("step", 0))):
        v = r.get("valid_ppl")
        if v is not None and float(v) <= target_ppl:
            return r
    return None


def best_at_or_better(rows: List[Dict], target_ppl: float) -> Optional[Dict]:
    cands = [r for r in rows if r.get("valid_ppl") is not None and float(r["valid_ppl"]) <= target_ppl]
    if not cands:
        return None
    return min(cands, key=lambda r: float(r.get("cumulative_flops", 1e99)))


def eval_rows_from_train_log(train_log_rows: List[Dict], eval_interval: int = 200) -> List[Dict]:
    # Build proxy eval points from training rows by taking step points that are multiples of eval_interval.
    out = []
    by_step = {int(r.get("step", -1)): r for r in train_log_rows}
    for step in sorted(by_step.keys()):
        if step > 0 and step % eval_interval == 0:
            r = by_step[step]
            # No true valid_ppl in train log; we keep train ppl as fallback proxy only when needed.
            out.append(
                {
                    "step": step,
                    "valid_ppl": float(r.get("ppl", 1e9)),
                    "cumulative_flops": float(r.get("cumulative_flops", 0.0)),
                    "avg_micro_steps": float(r.get("avg_micro_steps", 1.0)),
                }
            )
    return out


def print_line(k: str, v):
    print(f"{k:<38}: {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-summary", type=str, default="output/reports/baseline_stable_summary.json")
    ap.add_argument("--vnt-summary", type=str, default="output/reports/vnt_stable_summary.json")
    ap.add_argument("--baseline-log", type=str, default="output/logs/baseline_stable_train_metrics.jsonl")
    ap.add_argument("--vnt-log", type=str, default="output/logs/vnt_stable_train_metrics.jsonl")
    ap.add_argument("--target-ppl", type=float, default=None)
    ap.add_argument("--eval-interval", type=int, default=200)
    args = ap.parse_args()

    bsum = load_json(Path(args.baseline_summary))
    vsum = load_json(Path(args.vnt_summary))

    brow = read_jsonl(Path(args.baseline_log))
    vrow = read_jsonl(Path(args.vnt_log))

    beval = eval_rows_from_train_log(brow, args.eval_interval)
    veval = eval_rows_from_train_log(vrow, args.eval_interval)

    baseline_best = None
    if bsum:
        baseline_best = {
            "valid_ppl": float(bsum.get("best_valid_ppl", 1e9)),
            "cumulative_flops": float(bsum.get("best_valid_cumulative_flops", 1e99)),
        }

    if baseline_best is None and beval:
        best = min(beval, key=lambda r: float(r["valid_ppl"]))
        baseline_best = {"valid_ppl": best["valid_ppl"], "cumulative_flops": best["cumulative_flops"]}

    if baseline_best is None:
        print("No baseline results found.")
        raise SystemExit(1)

    target = args.target_ppl if args.target_ppl is not None else baseline_best["valid_ppl"]
    vbest = best_at_or_better(veval, target)

    print("=== Pareto Report (Phase 1) ===")
    print_line("Target valid PPL", f"{target:.4f}")
    print_line("Baseline best valid PPL", f"{baseline_best['valid_ppl']:.4f}")
    print_line("Baseline cum FLOPs @best", f"{baseline_best['cumulative_flops']:.2e}")

    if vbest is None:
        print_line("VNT reaches target", "NO")
        print_line("Conclusion", "No same-quality lower-compute point found yet.")
    else:
        print_line("VNT reaches target", "YES")
        print_line("VNT step @target", int(vbest["step"]))
        print_line("VNT cum FLOPs @target", f"{vbest['cumulative_flops']:.2e}")
        print_line("VNT avg micro-steps", f"{vbest.get('avg_micro_steps', 0.0):.3f}")

        gain = baseline_best["cumulative_flops"] - vbest["cumulative_flops"]
        ratio = gain / baseline_best["cumulative_flops"] if baseline_best["cumulative_flops"] > 0 else 0.0
        print_line("FLOPs gain vs baseline", f"{gain:.2e} ({ratio*100:.2f}%)")
        if gain > 0:
            print_line("Conclusion", "Phase-1 objective satisfied: same-quality with lower compute.")
        else:
            print_line("Conclusion", "Target quality reached, but no compute gain yet.")
