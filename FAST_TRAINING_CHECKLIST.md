# Fast Training Checklist

- [ ] Pick base model (7B/8B)
- [ ] Define benchmark task set
- [ ] Build clean instruction-tuning dataset
- [ ] Run baseline evaluation
- [ ] Run QLoRA fine-tuning (short cycle)
- [ ] Evaluate every N steps
- [ ] Stop at plateau / target reached
- [ ] Run 3 seeds for reproducibility
- [ ] Export final comparison table

## Run Log Fields

Log each run with:
- timestamp
- model_name
- method (LoRA/QLoRA)
- steps
- train_time_hours
- best_val_metric
- test_metric
- peak_vram_gb
- notes
