"""CLAUSE-OPT v0.1: hybrid matrix/AdamW optimizer.

Research prototype. Matrix parameters use a Muon-inspired Newton-Schulz
orthogonalized momentum update; vector and explicitly adaptive parameters
use AdamW. No performance advantage is claimed before controlled testing.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Optional

import torch
from torch import Tensor
from torch.optim import Optimizer


class ClauseOpt(Optimizer):
    """Hybrid optimizer for dense PyTorch parameters.

    Group algorithm values:
      matrix: 2-D momentum plus Newton-Schulz update
      adaptive: AdamW-style update
      auto: matrix for 2-D tensors, adaptive otherwise

    Embeddings and output heads can be assigned to an adaptive group.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        matrix_steps: int = 5,
        matrix_lr_scale: float = 1.0,
        max_update_ratio: Optional[float] = 0.05,
        algorithm: str = "auto",
    ) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps <= 0 or weight_decay < 0:
            raise ValueError("eps must be positive and weight_decay non-negative")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if matrix_steps < 1 or matrix_lr_scale <= 0:
            raise ValueError("matrix_steps must be >= 1 and matrix_lr_scale > 0")
        if max_update_ratio is not None and max_update_ratio <= 0:
            raise ValueError("max_update_ratio must be > 0 or None")
        if algorithm not in {"auto", "matrix", "adaptive"}:
            raise ValueError("Unknown algorithm")

        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            momentum=momentum, nesterov=nesterov, matrix_steps=matrix_steps,
            matrix_lr_scale=matrix_lr_scale, max_update_ratio=max_update_ratio,
            algorithm=algorithm,
        )
        super().__init__(params, defaults)

    @staticmethod
    @torch.no_grad()
    def _orthogonalize(matrix: Tensor, steps: int, eps: float) -> Tensor:
        """Approximate a semi-orthogonal matrix using Newton-Schulz iterations."""
        if matrix.ndim != 2:
            raise ValueError("Newton-Schulz input must be 2-D")
        x = matrix.float()
        transposed = x.shape[0] > x.shape[1]
        if transposed:
            x = x.T
        x = x / (torch.linalg.vector_norm(x) + eps)

        # Muon-style quintic polynomial coefficients; approximation only.
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            gram = x @ x.T
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        return x.T if transposed else x

    @staticmethod
    def _trust_scale(
        parameter: Tensor, update: Tensor, lr: float,
        max_ratio: Optional[float], eps: float,
    ) -> float:
        if max_ratio is None:
            return 1.0
        p_norm = torch.linalg.vector_norm(parameter.float())
        u_norm = torch.linalg.vector_norm(update.float())
        ratio = float((lr * u_norm / (p_norm + eps)).item())
        if not math.isfinite(ratio):
            return 0.0
        return 1.0 if ratio <= max_ratio else max_ratio / max(ratio, eps)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            decay = group["weight_decay"]
            algorithm = group["algorithm"]

            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("CLAUSE-OPT v0.1 does not support sparse gradients")

                chosen = algorithm
                if chosen == "auto":
                    chosen = "matrix" if parameter.ndim == 2 else "adaptive"
                if chosen == "matrix" and parameter.ndim != 2:
                    raise ValueError("algorithm='matrix' requires 2-D parameters")

                state = self.state[parameter]
                grad32 = grad.detach().float()

                if chosen == "matrix":
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(
                            parameter, dtype=torch.float32,
                            memory_format=torch.preserve_format,
                        )
                    momentum_buffer = state["momentum_buffer"]
                    momentum_buffer.mul_(group["momentum"]).add_(grad32)
                    if group["nesterov"]:
                        direction = grad32.add(momentum_buffer, alpha=group["momentum"])
                    else:
                        direction = momentum_buffer

                    update = self._orthogonalize(direction, group["matrix_steps"], eps)
                    effective_lr = lr * group["matrix_lr_scale"]
                    trust = self._trust_scale(
                        parameter, update, effective_lr, group["max_update_ratio"], eps
                    )
                    if decay:
                        parameter.mul_(1.0 - lr * decay)
                    parameter.add_(update.to(parameter.dtype), alpha=-effective_lr * trust)

                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(
                            parameter, dtype=torch.float32,
                            memory_format=torch.preserve_format,
                        )
                        state["exp_avg_sq"] = torch.zeros_like(
                            parameter, dtype=torch.float32,
                            memory_format=torch.preserve_format,
                        )
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad32, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad32, grad32, value=1.0 - beta2)

                    step = state["step"]
                    m_hat = exp_avg / (1.0 - beta1 ** step)
                    v_hat = exp_avg_sq / (1.0 - beta2 ** step)
                    update = m_hat / (v_hat.sqrt() + eps)
                    trust = self._trust_scale(
                        parameter, update, lr, group["max_update_ratio"], eps
                    )
                    if decay:
                        parameter.mul_(1.0 - lr * decay)
                    parameter.add_(update.to(parameter.dtype), alpha=-lr * trust)

        return loss
