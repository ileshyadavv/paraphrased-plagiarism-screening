"""
Stage 2 — embedding model wrappers for bi-encoder retrieval.

Four models are compared (methodology §1.5):
  1. TF-IDF cosine   — lexical baseline; lower bound for semantic models
  2. Sentence-BERT   — established bi-encoder baseline (all-mpnet-base-v2)
  3. E5-large-v2     — MTEB top-tier; requires query/passage prefix (Wang et al. 2024)
  4. BM25            — probabilistic sparse retrieval; used in RRF hybrid fusion

All dense encoders expose:
  encoder.encode_queries(texts)  → np.ndarray (n, d), L2-normalised
  encoder.encode_passages(texts) → np.ndarray (n, d), L2-normalised

BM25Retriever exposes:
  retriever.index(corpus_texts)         — build index
  retriever.get_scores(query_text) → np.ndarray (n,)
  retriever.top_k(query_text, k)  → list[int]

References
----------
Wang et al. 2024 : E5 — Text Embeddings by Weakly-Supervised Contrastive Pre-training
Reimers & Gurevych 2019 : Sentence-BERT
Robertson & Zaragoza 2009 : The Probabilistic Relevance Framework: BM25 and Beyond
"""

from __future__ import annotations

import numpy as np


# ── TF-IDF baseline ───────────────────────────────────────────────────────────

class TFIDFEncoder:
    """
    Lexical TF-IDF cosine baseline. Fit on a training corpus; encode at inference.
    Establishes the lower bound — shows how much paraphrasing degrades lexical retrieval.
    """

    def __init__(self, min_df: int = 1):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=min_df,
            sublinear_tf=True,
        )
        # min_df=1 (default): retain all terms.
        # Within-document retrieval corpora are small (~24 source paragraphs);
        # min_df=2 prunes paragraph-specific technical vocabulary (e.g.
        # "vesicular stomatitis") that appears only once but is the primary
        # alignment signal. IDF already downweights globally frequent terms —
        # an additional hard frequency cutoff produces silent zero vectors for
        # unique-vocabulary paragraphs. Use min_df>1 only for large cross-
        # document corpora where hapax legomena are noise rather than signal.
        self._min_df = min_df
        self._fitted = False

    def fit(self, texts: list[str]) -> "TFIDFEncoder":
        self._vec.fit(texts)
        self._fitted = True
        return self

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TFIDFEncoder.fit() must be called before encoding")
        mat = self._vec.transform(texts)
        from sklearn.preprocessing import normalize
        dense = normalize(mat, norm="l2").toarray().astype(np.float32)
        zero_rows = (dense == 0).all(axis=1)
        if zero_rows.any():
            import warnings
            warnings.warn(
                f"TFIDFEncoder: {zero_rows.sum()}/{len(texts)} texts produced zero "
                "vectors — no vocabulary overlap with fitted corpus. Those paragraphs "
                f"cannot be retrieved. Consider lowering min_df (currently {self._min_df}).",
                RuntimeWarning,
                stacklevel=3,
            )
        return dense

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    @property
    def name(self) -> str:
        return "tfidf"


# ── Dense bi-encoder base ─────────────────────────────────────────────────────

class SentenceBERTEncoder:
    """
    Sentence-BERT bi-encoder (all-mpnet-base-v2 by default).
    Symmetric model — same encoding for queries and passages.
    Used as the dense retrieval baseline before asymmetric E5.
    """

    MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

    def __init__(self, model_name: str | None = None, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(
            model_name or self.MODEL_NAME, device=device
        )
        self._device = device

    def _encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    def encode_queries(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._encode(texts, batch_size)

    def encode_passages(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._encode(texts, batch_size)

    @property
    def name(self) -> str:
        return "sbert"


# ── E5 asymmetric encoder ─────────────────────────────────────────────────────

class E5Encoder(SentenceBERTEncoder):
    """
    E5-large-v2 asymmetric bi-encoder (Wang et al. 2024).

    E5 requires a task-specific prefix:
      - Queries (paraphrased paragraphs):  "query: <text>"
      - Passages (source paragraphs):      "passage: <text>"

    This prefix distinction is what makes E5 stronger than symmetric models
    for asymmetric retrieval (query form ≠ passage form), which is exactly
    the plagiarism detection setting: paraphrased text vs. original text.

    Selected based on MTEB leaderboard performance for semantic textual
    similarity tasks (Muennighoff et al. 2023).
    """

    MODEL_NAME = "intfloat/e5-large-v2"

    def encode_queries(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        prefixed = [f"query: {t}" for t in texts]
        return self._encode(prefixed, batch_size)

    def encode_passages(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        prefixed = [f"passage: {t}" for t in texts]
        return self._encode(prefixed, batch_size)

    @property
    def name(self) -> str:
        return "e5-large-v2"


# ── BM25 sparse retriever ─────────────────────────────────────────────────────

class BM25Retriever:
    """
    BM25Okapi sparse retriever for hybrid RRF fusion with dense models.

    Treats each paragraph as a tokenised document. Used alongside a dense
    bi-encoder: their top-k ranked lists are fused via Reciprocal Rank Fusion
    in align.py. BM25 contributes lexical precision while dense models provide
    semantic recall — hybrid consistently outperforms either alone (Cormack 2009).

    Tokenisation: simple whitespace split after lowercasing. Sufficient for
    scientific text where domain-specific multi-word terms (e.g. "vesicular
    stomatitis virus") remain distinctive even without stemming.

    Dependency: rank_bm25 (pip install rank_bm25)
    """

    def __init__(self) -> None:
        self._bm25 = None
        self._corpus_size = 0

    def index(self, corpus_texts: list[str]) -> "BM25Retriever":
        """Build BM25 index from a list of passage texts."""
        from rank_bm25 import BM25Okapi
        tokenised = [t.lower().split() for t in corpus_texts]
        self._bm25 = BM25Okapi(tokenised)
        self._corpus_size = len(corpus_texts)
        return self

    def get_scores(self, query_text: str) -> np.ndarray:
        """Return BM25 scores for all corpus documents given a query text."""
        if self._bm25 is None:
            raise RuntimeError("BM25Retriever.index() must be called before get_scores()")
        tokens = query_text.lower().split()
        return self._bm25.get_scores(tokens).astype(np.float32)

    def top_k(self, query_text: str, k: int) -> list[int]:
        """Return indices of top-k corpus documents for a query, sorted descending."""
        scores = self.get_scores(query_text)
        k = min(k, self._corpus_size)
        top_idx = np.argpartition(scores, -k)[-k:]
        return top_idx[np.argsort(scores[top_idx])[::-1]].tolist()

    @property
    def name(self) -> str:
        return "bm25"
