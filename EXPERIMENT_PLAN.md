# Experiment Plan (8 Rounds)

## Global Rules
- Change only 1-2 factors per round.
- Keep dataset, eval interval, and report format fixed.
- Roll back only the latest round if unstable.

## Metrics to record every round
- best_valid_ppl
- last_valid_ppl
- cumulative_flops_at_best
- tokens_per_second
- peak_vram_gb
- wall_clock_hours
- stability_notes (NaN/OOM/divergence)

## Round 0: Baseline
- Purpose: establish a clean reference.
- Changes: none.
- Gate to continue: stable training and reproducible metrics.

## Round 1: RoPE + QK-Norm
- Purpose: improve attention stability and long-context behavior.
- Changes: enable rotary embeddings and QK-Norm only.
- Rollback trigger: >5% valid PPL degradation for 2 eval points.

## Round 2: Flash Attention
- Purpose: improve throughput.
- Changes: enable flash attention path (no long-short window yet).
- Checkpoint: speed gain without quality collapse.

## Round 3: Sequence/Batch Schedule
- Purpose: stabilize optimization.
- Changes: max_seq_len warmup schedule + batch size schedule.
- Checkpoint: smoother loss and better final PPL.

## Round 4: EoS-Aligned Packing
- Purpose: reduce packing noise.
- Changes: align sample starts at EoS and enforce max document length.
- Checkpoint: better sample efficiency at same FLOPs.

## Round 5: Value-side Enhancements
- Purpose: improve representation capacity.
- Changes: extra value embeddings + value gating (one-by-one if needed).
- Checkpoint: quality gain with stable training.

## Round 6: Multi-Token Prediction (MTP)
- Purpose: improve predictive learning signal.
- Changes: enable MTP with small weight first.
- Checkpoint: better quality without instability.

## Round 7: Optimizer Innovation
- Purpose: improve optimization efficiency.
- Changes: choose ONE first (Muon OR NorMuon OR cautious WD schedule).
- Checkpoint: compare against Round 6 at same compute budget.

## Round 8: High-risk Extras (Ablation-only)
- Candidates:
  - partial key offset
  - sparse attention gate
  - late untie embed/lm_head
  - paired head attention
  - bigram hash embedding
- Rule: test one at a time, never bundle all.

## Decision Logic
- If a round improves quality and/or compute Pareto: keep and continue.
- If unstable or regressive: revert to previous best and test next candidate.

## Deliverables
- `output/reports/round_results.csv`
- `output/reports/round_notes.md`
- final `RESULTS.md` update with best configuration.
