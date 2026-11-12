"""CLAUSE-OPT v1.0.0: hybrid matrix/adaptive optimizer.

Stable first public API release. Matrix parameters use a Muon-inspired Newton-Schulz
orthogonalized momentum update; other parameters use an AdamW-style update.
No performance advantage is claimed before controlled testing.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Optional

import torch
from torch import Tensor
from torch.optim import Optimizer


class ClauseOpt(Optimizer):
    """Hybrid optimizer for dense floating-point PyTorch parameters.

    Group algorithm values:
      matrix: 2-D momentum plus Newton-Schulz update
      adaptive: AdamW-style update
      auto: matrix for 2-D tensors, adaptive otherwise

    Embeddings, normalization parameters, biases and output heads can be
    assigned explicitly to an adaptive group.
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
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("lr must be finite and non-negative")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if len(betas) != 2 or not all(math.isfinite(x) and 0 <= x < 1 for x in betas):
            raise ValueError("betas must contain two finite values in [0, 1)")
        if not math.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError("momentum must be finite and in [0, 1)")
        if not isinstance(matrix_steps, int) or isinstance(matrix_steps, bool) or matrix_steps < 1:
            raise ValueError("matrix_steps must be a positive integer")
        if not math.isfinite(matrix_lr_scale) or matrix_lr_scale <= 0:
            raise ValueError("matrix_lr_scale must be finite and positive")
        if max_update_ratio is not None and (
            not math.isfinite(max_update_ratio) or max_update_ratio <= 0
        ):
            raise ValueError("max_update_ratio must be finite and positive, or None")
        if not isinstance(nesterov, bool):
            raise ValueError("nesterov must be a boolean")
        if algorithm not in {"auto", "matrix", "adaptive"}:
            raise ValueError("algorithm must be 'auto', 'matrix', or 'adaptive'")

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
        """Approximate a semi-orthogonal matrix with Newton-Schulz iterations."""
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
        parameter: Tensor,
        update: Tensor,
        lr: float,
        max_ratio: Optional[float],
        eps: float,
    ) -> Tensor:
        """Return a device-side scale; avoid a GPU-to-CPU scalar sync."""
        if max_ratio is None:
            return torch.ones((), device=parameter.device, dtype=torch.float32)
        p_norm = torch.linalg.vector_norm(parameter.detach().float())
        u_norm = torch.linalg.vector_norm(update.float())
        ratio = lr * u_norm / (p_norm + eps)
        return (max_ratio / (ratio + eps)).clamp(max=1.0)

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
                if not parameter.is_floating_point():
                    raise TypeError("CLAUSE-OPT requires floating-point parameters")
                if grad.is_sparse:
                    raise RuntimeError("CLAUSE-OPT v1.0.0 does not support sparse gradients")

                chosen = algorithm
                if chosen not in {"auto", "matrix", "adaptive"}:
                    raise ValueError("algorithm must be 'auto', 'matrix', or 'adaptive'")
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
                    update.mul_(trust)
                    if decay:
                        parameter.mul_(1.0 - lr * decay)
                    parameter.add_(update.to(parameter.dtype), alpha=-effective_lr)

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
                    update.mul_(trust)
                    if decay:
                        parameter.mul_(1.0 - lr * decay)
                    parameter.add_(update.to(parameter.dtype), alpha=-lr)

        return loss
