"""
Stage 2 — paragraph alignment via dense retrieval.

For each query paragraph p_B_i (from suspected document B), retrieve the
top-k most similar paragraphs from source document A using cosine similarity
over dense embeddings. At evaluation time the ground-truth match is known
(p_A_i — the paragraph that was paraphrased); at inference time it is not.

Retrieval backends
------------------
Two backends are available, selected automatically by corpus size:

  Numpy (n < FAISS_THRESHOLD):
    Exact cosine via matrix multiply (corpus @ query). Fastest for small
    corpora (scientific docs rarely exceed a few hundred paragraphs).

  FAISS IndexFlatIP (n >= FAISS_THRESHOLD):
    Exact inner product search. For L2-normalised vectors, inner product
    equals cosine similarity — results are bit-for-bit identical to the
    numpy path, never approximate. Activates at production/BibDB scale
    where per-document corpora exceed FAISS_THRESHOLD vectors. In current
    experiments (PaperMill: ~50 vectors/doc, Fake Papers: ~24 vectors/doc)
    this path is never triggered. Requires faiss-cpu; falls back to numpy
    with a warning if not installed.

  Batch querying (FAISS path only):
    index.search(query_matrix, k) evaluates all query paragraphs in a
    single BLAS call — more efficient than the numpy per-query loop at
    large scale.

References
----------
Johnson et al. 2019 : FAISS — Billion-scale Similarity Search with GPUs. IEEE Trans. Big Data.
Cormack et al. 2009 : Reciprocal Rank Fusion outperforms Condorcet and individual
                      rank learning methods. SIGIR.
"""

from __future__ import annotations

import warnings

import numpy as np

# ── FAISS configuration ───────────────────────────────────────────────────────

FAISS_THRESHOLD = 5_000
# Use FAISS when corpus has ≥ this many vectors.
#
# Empirically benchmarked on the development machine (Apple M-series, d=1024,
# 20 queries, 30 repetitions) — build-index + batch-search vs numpy per-query loop:
#   n=  500 → numpy 0.39ms, FAISS 1.36ms  → numpy wins
#   n= 1000 → numpy 0.46ms, FAISS 0.89ms  → numpy wins
#   n= 2000 → numpy 1.28ms, FAISS 1.76ms  → numpy wins
#   n= 5000 → numpy 6.40ms, FAISS 4.87ms  → FAISS wins  ← crossover
#   n=10000 → numpy 12.2ms, FAISS 9.20ms  → FAISS wins
#
# The crossover is hardware-dependent (BLAS implementation, CPU cache size).
# 5000 is conservative; on Linux/Intel MKL the crossover may differ.
# Current experiments never approach this threshold:
#   PaperMill:       ~50 vectors/doc-pair   (sliding window: ~98)
#   Fake Papers:  ~24 vectors/doc-pair   (sliding window: ~46)
# This constant activates at BibDB-scale production deployment.


def _faiss_available() -> bool:
    """Return True if faiss-cpu (or faiss-gpu) is importable."""
    try:
        import faiss  # noqa: F401
        return True
    except ImportError:
        return False


def _build_faiss_index(corpus_embs: np.ndarray):
    """
    Build an exact FAISS IndexFlatIP from L2-normalised embeddings.

    IndexFlatIP computes exact inner products — for L2-normalised vectors
    this is mathematically identical to cosine similarity. Results are
    bit-for-bit the same as the numpy dot-product path; there is no
    approximation. FAISS is faster at large n due to BLAS optimisation.

    Parameters
    ----------
    corpus_embs : (n, d) float32 L2-normalised embedding matrix

    Returns
    -------
    faiss.IndexFlatIP ready for search
    """
    import faiss
    corpus_c = np.ascontiguousarray(corpus_embs, dtype=np.float32)
    index = faiss.IndexFlatIP(corpus_c.shape[1])
    index.add(corpus_c)
    return index


def _query_faiss_batch(
    index,
    query_embs: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Batch query a FAISS index for all query vectors at once.

    Parameters
    ----------
    index      : faiss.IndexFlatIP built by _build_faiss_index()
    query_embs : (q, d) float32 query embedding matrix
    k          : number of results per query

    Returns
    -------
    indices : (q, k) int64  — corpus positions sorted descending by score
    scores  : (q, k) float32 — inner product scores (= cosine for normalised vecs)
    """
    query_c = np.ascontiguousarray(query_embs, dtype=np.float32)
    scores, indices = index.search(query_c, k)   # (q, k) each, already sorted desc
    return indices, scores


def top_k_cosine(
    query: np.ndarray,
    corpus: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Retrieve top-k most similar corpus entries for a single query vector.

    Parameters
    ----------
    query  : (d,) normalised embedding vector
    corpus : (n, d) normalised embedding matrix
    k      : number of candidates to return

    Returns
    -------
    indices : (k,) indices into corpus, sorted descending by similarity
    scores  : (k,) cosine similarity scores
    """
    sims = corpus @ query                            # (n,) — cosine sim when both normalised
    k = min(k, len(sims))
    if k <= 0:
        return np.array([], dtype=np.intp), np.array([], dtype=np.float32)
    top_idx = np.argpartition(sims, -k)[-k:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
    return top_idx, sims[top_idx]


def recall_at_k(
    query_embs: np.ndarray,
    corpus_embs: np.ndarray,
    correct_indices: list[int],
    k_vals: list[int],
) -> dict[int, float]:
    """
    Recall@k for within-document alignment.

    For each query paragraph i, check whether corpus[correct_indices[i]]
    appears in the top-k retrieved candidates.

    Parameters
    ----------
    query_embs     : (q, d) embedding matrix for query paragraphs
    corpus_embs    : (n, d) embedding matrix for source paragraphs
    correct_indices: ground-truth corpus index for each query (len = q)
    k_vals         : list of k values to evaluate

    Returns
    -------
    {k: recall_at_k} for each k in k_vals
    """
    max_k = max(k_vals)
    hits = {k: 0 for k in k_vals}

    for i, (q_emb, gt_idx) in enumerate(zip(query_embs, correct_indices)):
        top_idx, _ = top_k_cosine(q_emb, corpus_embs, max_k)
        for k in k_vals:
            if gt_idx in top_idx[:k]:
                hits[k] += 1

    n = len(correct_indices)
    return {k: hits[k] / n if n else 0.0 for k in k_vals}


def build_sliding_window_corpus(
    corpus_embs: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int | None]]]:
    """
    Extend the source corpus with averaged embeddings of consecutive paragraph pairs.

    Plagiarists sometimes split one source paragraph into two shorter ones
    during paraphrasing. A query paragraph from the suspected document may
    therefore align better to the *concatenation* of two consecutive source
    paragraphs than to either individually.

    The extended corpus contains:
      - All n individual source paragraphs (indices 0..n-1)
      - All n-1 consecutive pairs, represented as the L2-normalised mean of
        their two embeddings (indices n..2n-2)

    Parameters
    ----------
    corpus_embs : (n, d) L2-normalised embedding matrix for source paragraphs

    Returns
    -------
    extended_embs : (2n-1, d) extended corpus, each row L2-normalised
    index_map     : list of (i, j) — individual paragraph i, or pair (i, i+1)
                    where j = i+1. Used to recover original paragraph indices
                    from extended corpus positions.
    """
    n = len(corpus_embs)
    index_map: list[tuple[int, int | None]] = [(i, None) for i in range(n)]

    if n < 2:
        return corpus_embs, index_map

    pair_embs = []
    for i in range(n - 1):
        mean_emb = corpus_embs[i] + corpus_embs[i + 1]
        norm = np.linalg.norm(mean_emb)
        pair_embs.append(mean_emb / norm if norm > 0 else mean_emb)
        index_map.append((i, i + 1))

    extended = np.vstack([corpus_embs, np.stack(pair_embs)]).astype(np.float32)
    return extended, index_map


def align_document_pair(
    query_embs: np.ndarray,
    corpus_embs: np.ndarray,
    k: int,
    sliding_window: bool = True,
) -> list[dict]:
    """
    Produce top-k aligned paragraph pairs for a (source, suspected) document pair.
    Used at inference time (no ground truth) to feed Stage 3.

    Backend selection is automatic:
      - n < FAISS_THRESHOLD  → numpy exact cosine (per-query loop)
      - n >= FAISS_THRESHOLD → FAISS IndexFlatIP (batch query, same results)

    Parameters
    ----------
    query_embs     : (q, d) embeddings of suspected document paragraphs
    corpus_embs    : (n, d) embeddings of source document paragraphs
    k              : number of candidate source paragraphs (or pairs) per query
    sliding_window : if True, also consider consecutive paragraph pairs as
                     candidates — handles cases where plagiarists split one
                     source paragraph into two during paraphrasing

    Returns
    -------
    List of dicts: {query_idx, corpus_idx, corpus_idx2, score, rank, is_pair}
      corpus_idx2 is set for sliding-window pair candidates (None otherwise).
    """
    if sliding_window and len(corpus_embs) >= 2:
        search_embs, index_map = build_sliding_window_corpus(corpus_embs)
    else:
        search_embs = corpus_embs
        index_map   = [(i, None) for i in range(len(corpus_embs))]

    actual_k = min(k, len(search_embs))
    if actual_k <= 0:
        return []

    results = []

    if len(search_embs) >= FAISS_THRESHOLD:
        # ── FAISS batch path ──────────────────────────────────────────────
        # Build index once; search all query paragraphs in a single BLAS call.
        # Activates at production scale (current experiments never reach this).
        if not _faiss_available():
            warnings.warn(
                f"Corpus has {len(search_embs)} vectors (>= FAISS_THRESHOLD={FAISS_THRESHOLD}) "
                "but faiss-cpu is not installed. Falling back to numpy. "
                "Install with: pip install faiss-cpu",
                RuntimeWarning,
                stacklevel=2,
            )
            # Fall through to numpy path below
        else:
            index = _build_faiss_index(search_embs)
            all_indices, all_scores = _query_faiss_batch(index, query_embs, actual_k)
            for q_idx, (top_indices, top_scores) in enumerate(
                zip(all_indices, all_scores)
            ):
                for rank, (c_idx, score) in enumerate(zip(top_indices, top_scores)):
                    if c_idx < 0:      # FAISS padding — only if actual_k > n (guarded above)
                        continue
                    i, j = index_map[int(c_idx)]
                    results.append({
                        "query_idx":   int(q_idx),
                        "corpus_idx":  int(i),
                        "corpus_idx2": int(j) if j is not None else None,
                        "score":       float(score),
                        "rank":        rank + 1,
                        "is_pair":     j is not None,
                    })
            return results

    # ── Numpy path ────────────────────────────────────────────────────────
    # Exact cosine via argpartition. Faster than FAISS for small corpora
    # due to lower overhead (no index construction, no BLAS startup cost).
    for q_idx, q_emb in enumerate(query_embs):
        top_idx, scores = top_k_cosine(q_emb, search_embs, actual_k)
        for rank, (c_idx, score) in enumerate(zip(top_idx, scores)):
            i, j = index_map[int(c_idx)]
            results.append({
                "query_idx":   int(q_idx),
                "corpus_idx":  int(i),
                "corpus_idx2": int(j) if j is not None else None,
                "score":       float(score),
                "rank":        rank + 1,
                "is_pair":     j is not None,
            })
    return results


# ── Hard negative mining ──────────────────────────────────────────────────────

def mine_hard_negatives(
    query_embs: np.ndarray,
    corpus_embs: np.ndarray,
    correct_indices: list[int],
    k: int = 50,
    n_negatives: int = 5,
) -> list[dict]:
    """
    Mine hard negatives from dense retrieval output.

    For each query paragraph at position i, retrieve the top-k corpus paragraphs
    and return the top `n_negatives` that are NOT the ground-truth match. These
    are semantically close to the query but not the true paraphrase — exactly the
    hard negatives needed for contrastive fine-tuning of the bi-encoder.

    Use case: collect these pairs across all 1,000 Fake Papers documents, then
    fine-tune E5 with a contrastive loss (e.g. MultipleNegativesRankingLoss from
    sentence-transformers) to push hard negatives further from the query.

    Parameters
    ----------
    query_embs     : (q, d) embedding matrix for query (paraphrased) paragraphs
    corpus_embs    : (n, d) embedding matrix for source (original) paragraphs
    correct_indices: ground-truth corpus index for each query — correct_indices[i]
                     is the index in corpus_embs that query i should retrieve
    k              : retrieval depth to search for hard negatives (k >> n_negatives)
    n_negatives    : how many hard negatives to return per query

    Returns
    -------
    List of dicts:
      query_idx  : index into query_embs
      neg_idx    : index into corpus_embs (hard negative)
      score      : cosine similarity of (query, hard negative) — high = harder
      rank       : rank of this negative in the top-k (1-indexed, excluding gt)
    """
    results = []
    for q_idx, (q_emb, gt_idx) in enumerate(zip(query_embs, correct_indices)):
        top_idx, scores = top_k_cosine(q_emb, corpus_embs, k)
        neg_rank = 0
        for c_idx, score in zip(top_idx, scores):
            if int(c_idx) == gt_idx:
                continue
            neg_rank += 1
            results.append({
                "query_idx": int(q_idx),
                "neg_idx":   int(c_idx),
                "score":     float(score),
                "rank":      neg_rank,
            })
            if neg_rank >= n_negatives:
                break
    return results


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    rankings: list[list[int]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """
    Combine multiple ranked lists via Reciprocal Rank Fusion (RRF).

    RRF(d) = Σ_r  1 / (k + rank_r(d))

    Each input ranked list contributes equally. The constant k=60 was chosen
    empirically in Cormack et al. 2009 and is the standard default across
    retrieval benchmarks.

    Parameters
    ----------
    rankings : list of ranked document-index lists, highest rank first.
               Each list can be any subset of the full corpus — documents not
               present in a list are treated as having infinite rank (score=0).
    k        : rank dampening constant (default 60, Cormack et al. 2009)

    Returns
    -------
    List of (doc_idx, rrf_score) sorted descending by score.
    """
    scores: dict[int, float] = {}
    for ranked_list in rankings:
        for rank, doc_idx in enumerate(ranked_list, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_top_k(
    query_text: str,
    query_emb: np.ndarray,
    corpus_embs: np.ndarray,
    bm25_retriever,
    k: int,
    rrf_k: int = 60,
    retrieval_depth: int | None = None,
) -> list[tuple[int, float]]:
    """
    Hybrid BM25 + dense retrieval for a single query using RRF fusion.

    Fuses BM25 (lexical) and cosine (semantic) top-k ranked lists using
    Reciprocal Rank Fusion. Hybrid consistently outperforms either retriever
    alone on BEIR benchmarks (Thakur et al. 2021), and is expected to help
    on cross-document paragraph alignment where both papers share domain
    vocabulary (making BM25 less discriminative) but also use distinct
    technical phrasing (where BM25 remains complementary).

    Parameters
    ----------
    query_text      : raw text of the paraphrased (query) paragraph
    query_emb       : (d,) L2-normalised embedding of the query paragraph
    corpus_embs     : (n, d) L2-normalised embedding matrix of source paragraphs
    bm25_retriever  : BM25Retriever instance already indexed on the source corpus
    k               : final number of candidates to return
    rrf_k           : RRF dampening constant (default 60)
    retrieval_depth : how deep each retriever goes before fusion (default: max(k*2, 20))

    Returns
    -------
    List of (corpus_idx, rrf_score) sorted descending, length ≤ k.
    """
    depth = retrieval_depth or max(k * 2, 20)

    # Dense top-depth
    dense_idx, _ = top_k_cosine(query_emb, corpus_embs, depth)
    dense_ranking = dense_idx.tolist()

    # BM25 top-depth
    bm25_ranking = bm25_retriever.top_k(query_text, depth)

    fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking], k=rrf_k)
    return fused[:k]


def recall_at_k_hybrid(
    query_texts: list[str],
    query_embs: np.ndarray,
    corpus_embs: np.ndarray,
    bm25_retriever,
    correct_indices: list[int],
    k_vals: list[int],
    rrf_k: int = 60,
) -> dict[int, float]:
    """
    Recall@k for hybrid BM25 + dense retrieval.

    Mirrors recall_at_k() but uses hybrid_top_k() instead of top_k_cosine().
    Requires both query texts (for BM25) and embeddings (for dense).

    Parameters
    ----------
    query_texts    : raw texts of paraphrased paragraphs (for BM25 scoring)
    query_embs     : (q, d) embeddings of paraphrased paragraphs
    corpus_embs    : (n, d) embeddings of source paragraphs
    bm25_retriever : BM25Retriever already indexed on source corpus texts
    correct_indices: ground-truth corpus index for each query
    k_vals         : list of k values to evaluate
    rrf_k          : RRF dampening constant

    Returns
    -------
    {k: recall@k} for each k in k_vals
    """
    max_k = max(k_vals)
    hits = {k: 0 for k in k_vals}

    for q_text, q_emb, gt_idx in zip(query_texts, query_embs, correct_indices):
        fused = hybrid_top_k(q_text, q_emb, corpus_embs, bm25_retriever, max_k, rrf_k)
        top_indices = [idx for idx, _ in fused]
        for k in k_vals:
            if gt_idx in top_indices[:k]:
                hits[k] += 1

    n = len(correct_indices)
    return {k: hits[k] / n if n else 0.0 for k in k_vals}
