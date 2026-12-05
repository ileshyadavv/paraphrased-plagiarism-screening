"""Stage 3 — Excerpt-Level Paraphrase Classification."""
from .split import build_split
from .evaluate import evaluate_model

__all__ = ["build_split", "evaluate_model"]
