"""
Shared evaluation utilities used across all pipeline stages.

Metrics
-------
PR-AUC   : prioritised over ROC-AUC for imbalanced evaluation sets (Davis & Goadrich 2006).
P@k      : precision at k — relevant for editorial triage where only k cases are reviewed.
MAP      : mean average precision — ranking quality summary.
Bootstrap: paired bootstrap resampling for 95% CIs (Efron & Tibshirani 1994, §13.3).

References
----------
Davis & Goadrich 2006 : The Relationship Between Precision-Recall and ROC Curves. ICML.
Efron & Tibshirani 1994 : An Introduction to the Bootstrap. Chapman & Hall/CRC.
Elkan 2001 : The Foundations of Cost-Sensitive Learning. IJCAI.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ── Bootstrap ──────────────────────────────────────────────────────────────

def bootstrap_ci(
    values: Sequence[float],
    statistic=np.mean,
    n_resamples: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Percentile bootstrap confidence interval for a scalar statistic.

    With n ≤ 5 (current PaperMill coverage), the interval will be very wide.
    This is expected and honest — reported for methodological completeness.
    The interval will narrow as tier-3 normalisation and negative pairs are added.
    """
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    if len(arr) < 2:
        return (float("nan"), float("nan"))
    rng   = np.random.default_rng(seed)
    boots = [statistic(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_resamples)]
    lo    = (1 - ci_level) / 2 * 100
    hi    = (1 + ci_level) / 2 * 100
    return (float(np.percentile(boots, lo)), float(np.percentile(boots, hi)))


# ── Ranking metrics ────────────────────────────────────────────────────────

def precision_at_k(y_true: Sequence[int], y_score: Sequence[float], k: int) -> float:
    """Precision@k: fraction of top-k retrieved items that are positive."""
    pairs  = sorted(zip(y_score, y_true), reverse=True)
    top_k  = pairs[:k]
    return sum(label for _, label in top_k) / k if k else 0.0


def average_precision(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """
    Average precision (area under the precision-recall curve, interpolated at
    each relevant document). Equivalent to sklearn's average_precision_score
    but with no external dependency.
    """
    pairs   = sorted(zip(y_score, y_true), reverse=True)
    n_pos   = sum(y_true)
    if n_pos == 0:
        return 0.0
    ap      = 0.0
    n_hits  = 0
    for rank, (_, label) in enumerate(pairs, start=1):
        if label:
            n_hits += 1
            ap += n_hits / rank
    return ap / n_pos


def mean_average_precision(
    y_true_list: list[Sequence[int]],
    y_score_list: list[Sequence[float]],
) -> float:
    """MAP over multiple queries."""
    aps = [average_precision(yt, ys) for yt, ys in zip(y_true_list, y_score_list)]
    return float(np.mean(aps)) if aps else 0.0


# ── Calibration ────────────────────────────────────────────────────────────

def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """
    Brier score — mean squared error between predicted probabilities and binary outcomes.
    Lower is better; 0.0 is perfect. For a random classifier: Brier = p(1-p) where p
    is the positive prevalence — ≈0.10 at the PaperMill dataset's 11% prevalence (14/124),
    not 0.25 which applies only to balanced classes.
    Source: Brier 1950; Guo et al. 2017 (calibration of neural networks).
    """
    arr_t = np.asarray(y_true,  dtype=float)
    arr_p = np.asarray(y_prob,  dtype=float)
    return float(np.mean((arr_p - arr_t) ** 2))
