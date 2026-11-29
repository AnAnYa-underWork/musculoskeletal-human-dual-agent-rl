"""Statistical analysis helpers across independent evaluation trials."""

from typing import Dict, List
import numpy as np


def summarize_with_ci(values: List[float], confidence: float = 0.95) -> Dict[str, float]:
    """Compute mean, std (ddof=1), and 95% confidence interval for independent trials."""
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci_half": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci_half": 0.0, "ci_low": mean, "ci_high": mean}
    std = float(np.std(arr, ddof=1))
    z = 1.96 if abs(confidence - 0.95) < 1e-6 else 1.96
    ci_half = z * std / np.sqrt(n)
    return {
        "n": int(n),
        "mean": mean,
        "std": std,
        "ci_half": float(ci_half),
        "ci_low": float(mean - ci_half),
        "ci_high": float(mean + ci_half),
    }
