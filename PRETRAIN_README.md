# From-Scratch Pretraining (Single Machine)

## Files
- `pretrain_config.yaml`
- `tokenizer_build.py`
- `pretrain.py`
- `evaluate_pretrain.py`

## 1) Build vocab
```bash
python tokenizer_build.py --input ./input.txt --out ./output/pretrain_vocab.json --max-vocab 8000 --min-freq 1 --lowercase
```

## 2) Start pretraining
```bash
python pretrain.py --config pretrain_config.yaml --core-threshold 0.256525
```

## 3) Evaluate best checkpoint
```bash
python evaluate_pretrain.py --ckpt ./output/pretrain_checkpoints/pretrain_best.pt --text ./input.txt --seq-len 256 --iters 50 --batch-size 4
```

## Outputs
- checkpoints: `output/pretrain_checkpoints/`
- logs: `output/pretrain_train_log.jsonl`

## Notes
- This is a practical from-scratch baseline, not GPT-3.5-scale training.
- Increase `total_steps` and dataset quality for stronger results.
\n\n## CORE metric\n- CORE = 1 / (1 + val_bpb)\n- Training stops early once CORE >= threshold (default: 0.256525).\n

