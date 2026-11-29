"""Evaluation package for velocity-commanded musculoskeletal walking."""

from evaluation.metrics import compute_trial_metrics, aggregate_trial_metrics
from evaluation.statistical_analysis import summarize_with_ci
from evaluation.evaluate import evaluate_checkpoint

__all__ = [
    "compute_trial_metrics",
    "aggregate_trial_metrics",
    "summarize_with_ci",
    "evaluate_checkpoint",
]
