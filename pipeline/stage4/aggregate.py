"""
Stage 4 aggregation strategies for document-level risk scoring.

Given per-excerpt scores s_ij from Stage 3 ModernBERT, produces a
document-level risk score R(A, B) ∈ [0, 1].

Key finding (H4): at the 9.9% paragraph-level positive rate, max pooling
(Brier=0.107 on PaperMill confirmed positives) outperforms self-attention MIL
(Brier=0.827) because sparse paraphrasing makes max the sufficient statistic.
Mean pooling and attention-MIL dilute the signal over non-paraphrased pairs.
"""
import numpy as np
from typing import Sequence


def agg_max(scores: Sequence[float]) -> float:
    """Max pooling — any high-scoring excerpt signals plagiarism."""
    return float(np.max(scores))


def agg_mean(scores: Sequence[float]) -> float:
    """Mean pooling — dilutes signal at 9.9% positive rate."""
    return float(np.mean(scores))


def agg_topk(scores: Sequence[float], k: int = 5) -> float:
    """Top-k mean — average of k highest-scoring excerpts."""
    s = np.array(scores, dtype=float)
    return float(np.mean(np.sort(s)[::-1][:k]))


def agg_attention(scores: Sequence[float]) -> float:
    """
    Self-attention MIL: a_j = softmax(s)_j, R = sum(a_j * s_j).

    Zero-shot at document level — no bag-level supervision required.
    Attention weights derived directly from ModernBERT excerpt probabilities.
    Under sparse paraphrasing, reduces to a weighted mean dominated by
    high-scoring pairs (better than mean, but dominated by max in practice).
    """
    s = np.array(scores, dtype=float)
    w = np.exp(s - s.max())
    w /= w.sum()
    return float(np.dot(w, s))


def aggregate_document_scores(
    scores: Sequence[float],
    s_struct: float | None = None,
    alpha: float = 0.5,
    strategy: str = "max",
    k: int = 5,
) -> float:
    """
    Aggregate excerpt-level scores to a document risk score.

    Parameters
    ----------
    scores : excerpt-level ModernBERT probabilities (s_ij from Stage 3)
    s_struct : Stage 1 containment score for late fusion (optional)
    alpha : weight for semantic score in late fusion (default 0.5)
    strategy : one of 'max', 'mean', 'topk', 'attention'
    k : top-k parameter (used only when strategy='topk')

    Returns
    -------
    R ∈ [0, 1] — document-level risk score
    """
    if strategy == "max":
        r = agg_max(scores)
    elif strategy == "mean":
        r = agg_mean(scores)
    elif strategy == "topk":
        r = agg_topk(scores, k=k)
    elif strategy == "attention":
        r = agg_attention(scores)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}. Use 'max', 'mean', 'topk', or 'attention'.")

    if s_struct is not None:
        r = alpha * r + (1.0 - alpha) * s_struct

    return r
