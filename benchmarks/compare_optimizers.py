"""Small deterministic optimizer comparison; not a substitute for model-scale runs.

The CI job is CPU-only; repeat this protocol on the target GPU before drawing conclusions.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch
from torch import nn
from clause_opt import ClauseOpt


class ToyLanguageModel(nn.Module):
    def __init__(self, vocab: int = 32, width: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.proj1 = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.proj2 = nn.Linear(width, width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens):
        x = self.embedding(tokens)
        x = torch.nn.functional.gelu(self.proj1(x))
        x = self.norm(x)
        x = torch.nn.functional.gelu(self.proj2(x))
        return self.head(x)


def make_data(seed: int, batches: int, batch_size: int, seq: int, vocab: int):
    generator = torch.Generator().manual_seed(seed)
    # Generate inputs and targets separately: in-place assignment between
    # overlapping tensor views can raise a PyTorch overlap error.
    tokens = torch.randint(vocab, (batches, batch_size, seq), generator=generator)
    # A fixed next-token transformation creates a learnable, reproducible task.
    targets = (tokens + 1) % vocab
    return [(tokens[i], targets[i]) for i in range(batches)]


def build_optimizers(model, name, matrix_lr_scale=1.0):
    if name == "AdamW":
        return [torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)]
    if name.startswith("CLAUSE-OPT"):
        adaptive_names = ("embedding.", "head.", "norm.")
        adaptive, matrix = [], []
        for parameter_name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim == 2 and not parameter_name.startswith(adaptive_names):
                matrix.append(parameter)
            else:
                adaptive.append(parameter)
        return [ClauseOpt([
            {"params": matrix, "algorithm": "matrix"},
            {"params": adaptive, "algorithm": "adaptive"},
        ], lr=2e-3, weight_decay=0.01, max_update_ratio=0.05,
            matrix_lr_scale=matrix_lr_scale)]
    if name == "Muon":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("This PyTorch build does not provide torch.optim.Muon")
        muon_params, adam_params = [], []
        for parameter_name, parameter in model.named_parameters():
            if parameter.ndim == 2 and parameter_name.startswith(("proj1.", "proj2.")):
                muon_params.append(parameter)
            else:
                adam_params.append(parameter)
        return [
            torch.optim.Muon(muon_params, lr=2e-3, weight_decay=0.01),
            torch.optim.AdamW(adam_params, lr=2e-3, weight_decay=0.01),
        ]
    raise ValueError(name)


def run(name, seed, steps, batch_size, seq, vocab, width, device, matrix_lr_scale=1.0):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    else:
        torch.set_num_threads(1)
    model = ToyLanguageModel(vocab, width).to(device)
    optimizers = build_optimizers(model, name, matrix_lr_scale)
    train = [(x.to(device), y.to(device))
             for x, y in make_data(seed + 100, steps, batch_size, seq, vocab)]
    valid = [(x.to(device), y.to(device))
             for x, y in make_data(seed + 200, 8, batch_size, seq, vocab)]
    criterion = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    model.train()
    for tokens, targets in train:
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        logits = model(tokens)
        loss = criterion(logits.reshape(-1, vocab), targets.reshape(-1))
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    model.eval()
    losses = []
    with torch.no_grad():
        for tokens, targets in valid:
            logits = model(tokens)
            losses.append(criterion(logits.reshape(-1, vocab), targets.reshape(-1)).item())
    val_loss = sum(losses) / len(losses)
    return {
        "optimizer": name,
        "seed": seed,
        "steps": steps,
        "validation_loss": val_loss,
        "elapsed_seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "finite": math.isfinite(val_loss),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq", type=int, default=16)
    parser.add_argument("--vocab", type=int, default=32)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--matrix-lr-scales", default="1,2,4,8",
                        help="Comma-separated CLAUSE-OPT matrix LR scales to compare")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", default="benchmark-results.json")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.seq, args.vocab, args.width, args.seeds) < 1:
        parser.error("--steps, --batch-size, --seq, --vocab, --width, and --seeds must all be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is not available")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    try:
        matrix_scales = [float(value) for value in args.matrix_lr_scales.split(",")]
    except ValueError:
        parser.error("--matrix-lr-scales must be comma-separated numbers")
    if not matrix_scales or any(not math.isfinite(x) or x <= 0 for x in matrix_scales):
        parser.error("--matrix-lr-scales values must be finite and positive")

    variants = [("AdamW", 1.0)]
    variants.extend((f"CLAUSE-OPT x{scale:g}", scale) for scale in matrix_scales)
    if hasattr(torch.optim, "Muon"):
        variants.append(("Muon", 1.0))
    results = []
    for seed in range(args.seeds):
        for name, scale in variants:
            result = run(name, 1234 + seed, args.steps, args.batch_size,
                         args.seq, args.vocab, args.width, device, scale)
            result["matrix_lr_scale"] = scale if name.startswith("CLAUSE-OPT") else None
            print(json.dumps(result, sort_keys=True), flush=True)
            results.append(result)

    summary = {}
    for name, _ in variants:
        rows = [row for row in results if row["optimizer"] == name]
        summary[name] = {
            "runs": len(rows),
            "mean_validation_loss": sum(x["validation_loss"] for x in rows) / len(rows),
            "mean_steps_per_second": sum(x["steps_per_second"] for x in rows) / len(rows),
            "all_finite": all(x["finite"] for x in rows),
        }
    payload = {
        "note": "Synthetic benchmark only; not evidence of language-model-scale superiority.",
        "device": str(device),
        "config": vars(args),
        "summary": summary,
        "runs": results,
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
