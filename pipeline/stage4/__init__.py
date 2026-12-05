"""Stage 4 — Document-level aggregation of excerpt scores."""
from .aggregate import (
    agg_max,
    agg_mean,
    agg_topk,
    agg_attention,
    aggregate_document_scores,
)

__all__ = [
    "agg_max",
    "agg_mean",
    "agg_topk",
    "agg_attention",
    "aggregate_document_scores",
]
