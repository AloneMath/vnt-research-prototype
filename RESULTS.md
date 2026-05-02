# Results Snapshot

## A) VNT vs Baseline (Current)

### Baseline (reference)
- Params: 5,752,320
- Final valid PPL: 1.70
- Approx FLOPs/step (main batch): ~6.98e9
- Avg micro-steps: 1.00

### VNT (best stable run observed)
- Params: ~5,822,360 (auto-aligned within ±2%)
- Final valid PPL: ~1.92
- Approx FLOPs/step (main batch): ~1.01e10
- Avg micro-steps: ~1.75

### Interpretation
- Dynamic behavior is observable (`avg_micro_steps < 2.0` in some settings).
- Under current settings and local data, VNT does not yet beat baseline on quality/compute Pareto.

## B) Phase-1 Objective (Same Quality, Lower Compute)

Target: same quality as baseline (`valid ppl ~= 1.70`) with lower cumulative FLOPs.

Observed:
- VNT reached target quality in one run window.
- But cumulative FLOPs were higher than baseline (no compute gain).

Conclusion:
- **Not achieved yet**.

## C) Long-Context Sweep (Initial)

- Initial 128/256/512/1024 sweep indicates both models degrade as context grows under short-step settings.
- VNT did not show clear long-context advantage in that initial setup.
- Stabilized long-context config set has been prepared for reruns.

## D) From-Scratch Pretraining Track

- Added a from-scratch decoder-only pretraining scaffold (`pretrain.py`).
- Added CORE early-stop target:
  - `CORE = 1 / (1 + val_bpb)`
  - default threshold: `0.256525`

## Reproduce

- Baseline:
  - `python train.py --config config.yaml --model baseline --impl stable`
- VNT stable:
  - `python train.py --config config_vnt_stable.yaml --model vnt --impl stable`
- Pareto report:
  - `python pareto_report.py --target-ppl 1.70`
- From-scratch pretrain:
  - `python pretrain.py --config pretrain_config.yaml --core-threshold 0.256525`
