"""
Stage 2 — cross-encoder re-ranking for paragraph alignment candidates.

After the bi-encoder shortlists top-k candidates (align.py), a cross-encoder
re-ranks them by jointly attending to both the query and passage text. This is
the standard two-stage retrieval pipeline:

  Stage 2a: bi-encoder → top-K candidates  (fast, approximate)
  Stage 2b: cross-encoder → re-rank top-K  (slow, exact)

Cross-encoders are strictly more accurate than bi-encoders because they perform
full cross-attention over the concatenated (query, passage) pair — they see the
interaction between the two texts, not just their individual representations.
The cost is O(K) forward passes per query vs O(1) for bi-encoders, which is
acceptable for small K (e.g. K=20).

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Trained on MS MARCO passage retrieval (natural language queries / passages)
  - Outputs a single relevance score per (query, passage) pair
  - Lightweight (22M params); runs on CPU for K ≤ 50 within acceptable latency
  - For domain-adapted re-ranking, fine-tune on Fake Papers hard negatives
    (see mine_hard_negatives() in align.py) using a pairwise ranking loss

References
----------
Nogueira & Cho 2019 : Passage Re-ranking with BERT
Thakur et al. 2021  : BEIR — Heterogeneous Benchmark for Zero-Shot Evaluation
"""

from __future__ import annotations

import numpy as np


class CrossEncoderReranker:
    """
    Cross-encoder re-ranker wrapping sentence-transformers CrossEncoder.

    Usage
    -----
    reranker = CrossEncoderReranker(device="cpu")
    reranked = reranker.rerank(
        query_text="The vesicular stomatitis virus entities...",
        corpus_texts=source_paragraphs,         # list of all source para texts
        candidates=align_document_pair(...),    # output of align.py
        top_n=5,
    )
    # reranked is the same list, re-sorted by cross-encoder score descending
    """

    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
    ) -> None:
        from sentence_transformers.cross_encoder import CrossEncoder
        self._model_name = model_name or self.MODEL_NAME
        self._model = CrossEncoder(
            self._model_name,
            device=device,
            max_length=512,
        )
        self._device = device

    def score_pairs(
        self,
        query_text: str,
        passage_texts: list[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Score (query, passage) pairs with the cross-encoder.

        Parameters
        ----------
        query_text    : single query paragraph (paraphrased text)
        passage_texts : list of passage texts to score against the query
        batch_size    : number of pairs per forward pass

        Returns
        -------
        scores : (n,) float32 array — higher = more relevant
        """
        pairs = [(query_text, p) for p in passage_texts]
        return self._model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

    def rerank(
        self,
        query_text: str,
        corpus_texts: list[str],
        candidates: list[dict],
        top_n: int | None = None,
        batch_size: int = 32,
    ) -> list[dict]:
        """
        Re-rank bi-encoder candidates using cross-encoder scores.

        Takes the output of align_document_pair() (or align with hybrid retrieval)
        and re-scores each candidate by passing the (query, passage) pair through
        the cross-encoder. Returns the same list of dicts, re-sorted descending
        by cross-encoder score, with a new `ce_score` field added.

        For sliding-window pair candidates (is_pair=True), the passage text is
        formed by concatenating the two constituent paragraph texts with a newline.

        Parameters
        ----------
        query_text  : raw text of the query (paraphrased) paragraph
        corpus_texts: list of all source paragraph texts (indexed by corpus_idx)
        candidates  : list of dicts from align_document_pair() — each has
                      corpus_idx, corpus_idx2 (or None), score, rank, is_pair
        top_n       : return only the top-n re-ranked candidates (default: all)
        batch_size  : cross-encoder batch size

        Returns
        -------
        Re-ranked list of candidate dicts (same fields + ce_score, ce_rank).
        """
        if not candidates:
            return []

        passage_texts = []
        for cand in candidates:
            if cand["is_pair"] and cand["corpus_idx2"] is not None:
                text = corpus_texts[cand["corpus_idx"]] + "\n" + corpus_texts[cand["corpus_idx2"]]
            else:
                text = corpus_texts[cand["corpus_idx"]]
            passage_texts.append(text)

        ce_scores = self.score_pairs(query_text, passage_texts, batch_size)

        ranked = sorted(
            zip(candidates, ce_scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        result = []
        for ce_rank, (cand, ce_score) in enumerate(ranked, start=1):
            result.append({**cand, "ce_score": ce_score, "ce_rank": ce_rank})

        return result[:top_n] if top_n is not None else result

    def rerank_batch(
        self,
        query_texts: list[str],
        corpus_texts: list[str],
        candidates_per_query: list[list[dict]],
        top_n: int | None = None,
        batch_size: int = 32,
    ) -> list[list[dict]]:
        """
        Re-rank candidates for multiple queries in a single batched forward pass.

        More efficient than calling rerank() in a loop because pairs from all
        queries are batched together, reducing per-call overhead.

        Parameters
        ----------
        query_texts          : one text per query paragraph
        corpus_texts         : all source paragraph texts
        candidates_per_query : candidates_per_query[i] = output of align for query i
        top_n                : return top-n per query after re-ranking

        Returns
        -------
        List of re-ranked candidate lists, one per query.
        """
        all_pairs: list[tuple[str, str]] = []
        query_boundaries: list[tuple[int, int]] = []

        for q_text, candidates in zip(query_texts, candidates_per_query):
            start = len(all_pairs)
            for cand in candidates:
                if cand["is_pair"] and cand["corpus_idx2"] is not None:
                    passage = (corpus_texts[cand["corpus_idx"]]
                               + "\n" + corpus_texts[cand["corpus_idx2"]])
                else:
                    passage = corpus_texts[cand["corpus_idx"]]
                all_pairs.append((q_text, passage))
            query_boundaries.append((start, len(all_pairs)))

        if not all_pairs:
            return [[] for _ in query_texts]

        all_scores = self._model.predict(
            all_pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

        results = []
        for (start, end), candidates in zip(query_boundaries, candidates_per_query):
            ce_scores = all_scores[start:end]
            ranked = sorted(
                zip(candidates, ce_scores.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
            reranked = [
                {**cand, "ce_score": ce_score, "ce_rank": ce_rank}
                for ce_rank, (cand, ce_score) in enumerate(ranked, start=1)
            ]
            results.append(reranked[:top_n] if top_n is not None else reranked)

        return results

    @property
    def name(self) -> str:
        return self._model_name


def recall_at_k_reranked(
    reranked_results: list[list[dict]],
    correct_indices: list[int],
    k_vals: list[int],
) -> dict[int, float]:
    """
    Recall@k after cross-encoder re-ranking.

    Takes the output of CrossEncoderReranker.rerank_batch() and computes
    Recall@k using ce_rank (cross-encoder rank) rather than bi-encoder rank.

    Parameters
    ----------
    reranked_results : list of re-ranked candidate lists, one per query
    correct_indices  : ground-truth corpus_idx for each query
    k_vals           : list of k values

    Returns
    -------
    {k: recall@k} using ce_rank ordering
    """
    hits = {k: 0 for k in k_vals}
    n = len(correct_indices)

    for candidates, gt_idx in zip(reranked_results, correct_indices):
        # Candidates are already sorted by ce_rank ascending (1, 2, 3, ...)
        retrieved_by_k = {
            k: [c["corpus_idx"] for c in candidates if c["ce_rank"] <= k]
            for k in k_vals
        }
        for k in k_vals:
            if gt_idx in retrieved_by_k[k]:
                hits[k] += 1

    return {k: hits[k] / n if n else 0.0 for k in k_vals}
