# -*- coding: utf-8 -*-
"""Agreement and participant-clustered bootstrap intervals.

Agreement is the proportion of recordings in which the model's class equals the rule's. Confidence intervals are
percentile intervals (2.5th and 97.5th) of a bootstrap that resamples participants, not recordings.
"""
from __future__ import annotations

import collections
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def agreement(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, Any]:
    """Number of recordings, number in which the model's class equals the rule's, and the agreement rate."""
    n = len(y_true)
    agree = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return {"n": n, "agree": agree, "rate": (agree / n) if n else None}


def ci95(rates: np.ndarray) -> List[float]:
    """Percentile interval (2.5th and 97.5th) of bootstrap rates."""
    return [float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))]


def participant_bootstrap_ci(rows: Sequence[Dict[str, Any]], pred: Sequence[str], rng: np.random.Generator,
                             B: int) -> Tuple[List[float], int]:
    """95 % CI of agreement, resampling participants (per-participant counts) -> ([low, high], n participants)."""
    by = collections.defaultdict(lambda: [0, 0])
    for r, p in zip(rows, pred):
        by[r["id"]][0] += 1
        by[r["id"]][1] += int(p == r["rule_class"])
    arr = np.asarray(list(by.values()), dtype=float)
    k = arr.shape[0]
    idx = rng.integers(0, k, size=(B, k))
    rates = arr[idx, 1].sum(axis=1) / arr[idx, 0].sum(axis=1)
    return ci95(rates), k
