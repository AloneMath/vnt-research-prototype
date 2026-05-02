# VNT vs Baseline 对照表（可直接填论文）

## 实验设置
- 数据: input.txt (本地语料)
- 训练步数: 2000
- 参数对齐容差: ±2%
- 评测: valid/test perplexity

## 主结果表

| Model | Params | Avg Micro-Steps | Approx FLOPs/step | Valid PPL | Test PPL | 备注 |
|---|---:|---:|---:|---:|---:|---|
| Baseline Transformer | 5,752,320 | 1.00 | 6.98e9 | 1.70 |  | 你已跑完 |
| VNT (ms=2, old) | 5,822,360 | 2.00 | 1.15e10 | 1.85 |  | 参数对齐后第一轮 |
| VNT (dynamic stop) | 5,822,360 | 1.75~2.00 | 1.01e10~1.15e10 | 1.93 |  | stop 生效但不够 |
| VNT (ms=1, mem=32) |  |  |  |  |  | 本轮待跑 |

## 结论模板（填空）
1. 在参数对齐条件下，VNT 相对 Baseline 的 Valid PPL 变化为 ____。  
2. 在算力方面，VNT 的近似 FLOPs/step 变化为 ____。  
3. 动态控制是否显著触发（看 avg micro-steps）: ____。  
4. 是否达到“同等性能更低算力”主张: ____。  

## 后续可报告消融
- memory_slots: 16 / 32 / 64
- micro_steps: 1 / 2
- stop_threshold: 0.55 / 0.60 / 0.65
- vnt_budget_weight: 0.10 / 0.20 / 0.30
