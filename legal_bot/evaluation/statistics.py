"""Small-sample statistics for the evaluation reports."""

from __future__ import annotations

import math


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% by default)."""
    if n == 0:
        return (0, 1)
    p = successes / n
    denominator = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0, (centre - margin) / denominator), min(1, (centre + margin) / denominator))


def exact_mcnemar(b: int, c: int) -> float:
    """Exact McNemar test for two systems run on the same questions: a two-sided
    binomial test on the questions where exactly one system was right (b and c)."""
    n = b + c
    if n == 0:
        return 1
    tail = 0.0
    term = 2.0**-n  # C(n, 0) / 2^n
    for i in range(min(b, c) + 1):
        tail += term
        term *= (n - i) / (i + 1)
    return min(1, 2 * tail)
