"""Statistical reporting helpers for paper assets; no experiment mutation."""

from math import sqrt
from statistics import NormalDist


def wilson_interval(successes: int, tasks: int, alpha: float = 0.05):
    """Two-sided Wilson score interval for a task-level success proportion."""
    if tasks <= 0 or not 0 <= successes <= tasks:
        raise ValueError("Require 0 <= successes <= tasks and tasks > 0")
    z = NormalDist().inv_cdf(1 - alpha / 2)
    p = successes / tasks
    denominator = 1 + z * z / tasks
    center = (p + z * z / (2 * tasks)) / denominator
    radius = z * sqrt(p * (1 - p) / tasks + z * z / (4 * tasks * tasks)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)
