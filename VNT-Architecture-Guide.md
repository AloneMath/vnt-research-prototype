# VNT Architecture Guide

This document describes a practical path to evolve a standard Transformer into a
Von-Neumann-inspired Transformer (VNT) prototype.

## Goal

Convert a fixed, layer-static computation graph into three coordinated flows:
- Data flow: token hidden states
- Instruction flow: controller-selected operators
- Control flow: memory read/write and dynamic stop decisions

## Core Modules

1. ExternalMemory
- Differentiable key-value memory slots
- APIs: `read(query, read_gate)` and `write(x, write_gate)`

2. Controller
- Input: current hidden states + memory summary
- Output:
  - operator probabilities (`op_probs`)
  - read gate (`read_gate`)
  - write gate (`write_gate`)
  - stop probability (`stop_prob`)

3. ALUOps
- Minimal operator set:
  - self-attention
  - feed-forward network
  - memory retrieval path
- Output is a weighted mixture controlled by `op_probs`

4. VNTBlock
- Runs multiple micro-steps per block:
  - decode control signals
  - execute operator mixture
  - update memory
  - optionally stop early

## Patch Path from Standard Transformer

If your baseline has:
- token + positional embeddings
- stacked Transformer blocks
- LM head

Then apply this patch strategy:

1. Keep embeddings and LM head
2. Replace each standard block with `VNTBlock`
3. Add a top-level memory module
4. Reset memory at the start of each forward pass
5. Run control-execute-write micro-loops inside each VNT block

## Pseudocode

```python
# baseline
for block in self.blocks:
    x = block(x)

# VNT
self.memory.reset(batch_size=B, device=x.device)
for block in self.blocks:
    x = block(x, self.memory, tau=tau)
```

```python
# inside VNTBlock
for _ in range(micro_steps):
    op_probs, read_gate, write_gate, stop_prob = controller(x, mem_summary)
    mem_read = memory.read(x, read_gate)
    alu_out = alu.run(x, op_probs, mem_read)
    x = norm(x + dropout(alu_out))
    memory.write(x, write_gate)
    if stop_prob > threshold:
        break
```

## Training Recommendations

1. Primary objective
- Cross-entropy language modeling loss

2. Auxiliary objectives
- Control entropy regularization (avoid operator collapse)
- Compute budget regularization (discourage excessive micro-steps)
- Memory usage sparsity regularization (improve interpretability)

3. Example total loss

```text
L = L_ce + 0.01*L_entropy + 0.01*L_budget + 0.001*L_sparse
```

4. Practical schedule
- Warm start with `micro_steps=1`
- Gradually increase to `2~4`
- Anneal Gumbel temperature, e.g. `1.0 -> 0.5`

## Inference Modes

- Low-latency mode:
  - small micro-step budget
  - lower stop threshold
- High-quality mode:
  - larger micro-step budget
  - higher stop threshold
- Interpretability mode:
  - log per-step operator probabilities and gate values

## Current Repo Mapping

- Main VNT implementation:
  - `vnt_transformer.py` (experimental)
  - `vnt_transformer_stable.py` (stable)
- Baseline reference:
  - `baseline_transformer.py`
- Training/evaluation:
  - `train.py`, `eval.py`, `compare_runs.py`

## Scope Note

This repository is a research prototype. The architecture and conclusions are
subject to change with additional ablations, datasets, and seed sweeps.
