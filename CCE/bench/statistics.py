"""Small, dependency-free statistics helpers for paired engine matches."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence


def elo_from_score(score: float) -> float:
    """Convert a score fraction to logistic Elo difference."""
    if not 0.0 <= score <= 1.0:
        raise ValueError("score must be between 0 and 1")
    # Finite display for a perfect/zero score in a finite sample.
    clipped = min(0.999, max(0.001, score))
    return 400.0 * math.log10(clipped / (1.0 - clipped))


def paired_bootstrap_elo(
    pair_points: Sequence[float], *, samples: int = 10000, seed: int = 20261112
) -> tuple[float, float, float]:
    """Return observed Elo and percentile 95% CI by resampling color-reversed pairs.

    Each element is the candidate's total points from two games (range 0..2).
    Resampling pairs rather than individual games preserves the paired design.
    """
    if not pair_points:
        raise ValueError("at least one paired result is required")
    if samples < 100:
        raise ValueError("samples must be at least 100")
    if any(not 0.0 <= value <= 2.0 for value in pair_points):
        raise ValueError("each pair score must be between 0 and 2")

    observed = sum(pair_points) / (2.0 * len(pair_points))
    rng = random.Random(seed)
    n = len(pair_points)
    estimates = []
    for _ in range(samples):
        resampled = [pair_points[rng.randrange(n)] for _ in range(n)]
        score = sum(resampled) / (2.0 * n)
        estimates.append(elo_from_score(score))
    estimates.sort()
    low_index = max(0, int(0.025 * samples))
    high_index = min(samples - 1, int(0.975 * samples))
    return elo_from_score(observed), estimates[low_index], estimates[high_index]
