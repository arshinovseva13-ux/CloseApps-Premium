# CLAUSE-OPT v0.2

Experimental hybrid optimizer for Clause Astra, stored in CloseApps-Premium.

## Implemented

- Matrix path: momentum plus Muon-inspired Newton-Schulz orthogonalization
  for 2-D parameters.
- Adaptive path: AdamW-style first and second moments for vectors,
  embeddings, normalization parameters, and explicitly selected groups.
- Automatic routing: 2-D tensors use the matrix path by default; other
  tensors use the adaptive path.
- Optional update trust cap, a safety heuristic that is not yet proven
  to improve model quality.
- FP32 optimizer states and FP32 matrix calculations.
- Device-side trust scaling to avoid a scalar GPU-to-CPU synchronization.
- Validation of optimizer hyperparameters and explicit rejection of
  non-floating-point parameters and sparse gradients.

## Benchmarking

Run the deterministic synthetic comparison:

    python benchmarks/compare_optimizers.py --steps 100 --seeds 3

It compares AdamW and CLAUSE-OPT, and includes PyTorch Muon when the installed
PyTorch build exposes `torch.optim.Muon`. The task, initialization seeds,
training batches, and evaluation batches are held constant between methods.
The script reports validation loss and steps per second and writes
`benchmark-results.json`. It supports CUDA as well as CPU. On a CUDA machine,
run the same protocol with:

    python benchmarks/compare_optimizers.py --steps 1000 --seeds 3 --device cuda

The timer synchronizes CUDA before and after training so GPU timings are measured
correctly. Use the same GPU, model settings, data, and seeds for every optimizer.

The GitHub Actions benchmark runs on CPU. It is a smoke/comparison harness,
not a claim about GPU throughput or large-language-model quality. A real
Clause Astra experiment must use the same model, tokenized data, token budget,
hardware, and multiple seeds for every optimizer.

## Limitations

This is a research prototype, not a demonstrated state-of-the-art optimizer.
It has not yet been benchmarked at Clause Astra model scale. Synthetic task
results must not be treated as proof of general language-model superiority.
Automatic routing is a starting heuristic. Embeddings and output heads should
usually be assigned to the adaptive path until experiments justify otherwise.

The optimizer cannot guarantee a more capable model or perfect benchmark
scores. Quality also depends on architecture, data, compute, post-training,
and evaluation methodology.

## Install and test

    pip install -e .
    pip install pytest
    pytest -q

## Basic usage

    import torch
    from clause_opt import ClauseOpt

    model = MyModel()
    adaptive_parameters = [
        model.token_embedding.weight,
        model.output_head.weight,
        *[p for name, p in model.named_parameters()
          if "norm" in name.lower() or name.endswith(".bias")],
    ]
    adaptive_ids = {id(p) for p in adaptive_parameters}
    matrix_parameters = [
        p for p in model.parameters()
        if p.requires_grad and p.ndim == 2 and id(p) not in adaptive_ids
    ]

    optimizer = ClauseOpt([
        {"params": matrix_parameters, "algorithm": "matrix"},
        {"params": adaptive_parameters, "algorithm": "adaptive"},
    ], lr=1e-3, weight_decay=0.01)

    loss = model(input_ids, labels=labels).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

## Research protocol

1. Validate numerical behavior on synthetic matrices.
2. Compare equal-token and equal-compute training against AdamW and Muon.
3. Ablate the trust cap and matrix learning-rate scale.
4. Test multiple random seeds and held-out validation data.
5. Promote only mechanisms that improve quality reproducibly.
