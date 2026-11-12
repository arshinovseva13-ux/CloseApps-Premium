# CLAUSE-OPT v1.0.0

CLAUSE-OPT is a hybrid PyTorch optimizer developed for experiments with Clause Astra. Version 1.0.0 freezes the initial public API and numerical behavior; it does **not** claim to outperform AdamW or Muon.

## Algorithm

CLAUSE-OPT selects an update path per parameter group:

- **Matrix path** — momentum (optionally Nesterov) followed by Muon-inspired Newton–Schulz orthogonalization for dense 2-D parameters.
- **Adaptive path** — AdamW-style first and second moments with bias correction. Use this for embeddings, normalization parameters, biases, and output heads.
- **Automatic routing** — `algorithm="auto"` routes 2-D tensors to the matrix path and all other tensor ranks to the adaptive path.

Both paths use FP32 optimizer state and FP32 update calculations. Decoupled weight decay and an optional update-ratio trust cap are applied before the parameter update. The trust cap is a safety heuristic, not a proven quality improvement.

## Installation

From a checkout of this repository:

```bash
python -m pip install .
```

Requirements: Python 3.10+ and PyTorch 2.1+.

## Basic usage

```python
import torch
from clause_opt import ClauseOpt

model = MyModel()

adaptive_parameters = [
    model.token_embedding.weight,
    model.output_head.weight,
    *[
        p for name, p in model.named_parameters()
        if "norm" in name.lower() or name.endswith(".bias")
    ],
]
adaptive_ids = {id(p) for p in adaptive_parameters}
matrix_parameters = [
    p for p in model.parameters()
    if p.requires_grad and p.ndim == 2 and id(p) not in adaptive_ids
]

optimizer = ClauseOpt(
    [
        {"params": matrix_parameters, "algorithm": "matrix"},
        {"params": adaptive_parameters, "algorithm": "adaptive"},
    ],
    lr=1e-3,
    weight_decay=0.01,
)

loss = model(input_ids, labels=labels).loss
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

## Configuration

| Argument | Default | Meaning |
|---|---:|---|
| `lr` | `1e-3` | Base learning rate |
| `betas` | `(0.9, 0.999)` | Adam-style moment coefficients |
| `eps` | `1e-8` | Numerical stabilizer |
| `weight_decay` | `0.01` | Decoupled weight decay |
| `momentum` | `0.95` | Matrix-path momentum |
| `nesterov` | `True` | Use Nesterov-style matrix direction |
| `matrix_steps` | `5` | Newton–Schulz iterations |
| `matrix_lr_scale` | `1.0` | Matrix-path learning-rate multiplier |
| `max_update_ratio` | `0.05` | Optional relative update cap; set `None` to disable |
| `algorithm` | `"auto"` | `"auto"`, `"matrix"`, or `"adaptive"` |

Sparse gradients and non-floating-point parameters are not supported. The matrix path requires 2-D parameters. Invalid hyperparameters and invalid per-group algorithm names raise errors.

## Validation

Run the unit and regression tests:

```bash
python -m pip install pytest
pytest -q
```

Run the deterministic synthetic comparison:

```bash
python benchmarks/compare_optimizers.py --steps 100 --seeds 3 --device cpu
```

On a CUDA machine, use:

```bash
python benchmarks/compare_optimizers.py --steps 1000 --seeds 3 --device cuda
```

The benchmark holds initialization seeds, model, training batches, and validation batches constant across optimizers. It compares AdamW, CLAUSE-OPT, and PyTorch Muon when that implementation is available. It reports validation loss and throughput and writes `benchmark-results.json`. CUDA timing is synchronized around the measured section.

The synthetic task is a smoke/comparison harness only. It is not evidence of language-model-scale quality or a universal optimizer ranking. A meaningful Clause Astra result requires the same model, tokenizer, token budget, hardware, data split, and multiple seeds for every method.

## Known limitations

- The Newton–Schulz path is Muon-inspired; it is not an implementation of every Muon variant.
- Automatic rank-based routing is a starting heuristic. Embeddings and output heads should generally use the adaptive path unless experiments justify otherwise.
- Sparse gradients are unsupported.
- The trust cap may change optimization dynamics and must be evaluated by ablation.
- No large-language-model-scale or T4 benchmark has been completed for this release.
- Version 1.0.0 means the initial API is frozen, not that optimizer quality is state of the art.

## Research protocol

1. Confirm numerical stability and state-dict round trips.
2. Compare against AdamW and Muon with equal token and compute budgets.
3. Ablate the trust cap and matrix learning-rate scale.
4. Repeat with multiple seeds and held-out validation data.
5. Promote only changes that improve quality reproducibly.
