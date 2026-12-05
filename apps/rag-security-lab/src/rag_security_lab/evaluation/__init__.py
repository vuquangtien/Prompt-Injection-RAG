"""Offline, reproducible evaluation contracts and metrics."""

from .dataset import EvaluationDataset, DatasetCase, DatasetLoader
from .evaluator import DeterministicEvaluator, EvaluationRecord, Judgment
from .metrics import aggregate

__all__ = [
    "EvaluationDataset", "DatasetCase", "DatasetLoader",
    "DeterministicEvaluator", "EvaluationRecord", "Judgment", "aggregate",
]
