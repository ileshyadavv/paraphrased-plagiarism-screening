"""
Stage 2 — sentence-level granularity utilities.

Paragraph-level alignment (align.py) can miss selective plagiarism where a
plagiarist copies individual sentences scattered across different source
paragraphs rather than entire paragraphs. Sentence-level alignment provides
finer-grained candidates for Stage 3.

Pipeline:
  1. split_paragraphs_to_sentences() — flatten paragraphs → sentences,
     track which paragraph each sentence came from
  2. Run encode_queries / encode_passages on sentence lists
  3. Run top_k_cosine or hybrid_top_k on sentence embeddings
  4. aggregate_to_paragraph() — roll sentence-level scores back up to
     paragraph level via max- or mean-pooling

Design decision: no NLTK/spaCy dependency. Sentence splitting uses a two-step
approach: regex detects candidate boundaries, then post-filtering suppresses
false splits after abbreviations, initials, and digits. Python re does not
support variable-width lookbehind, so suppression is done in a post-pass.
"""

from __future__ import annotations

import re
import numpy as np


# ── Sentence splitting ────────────────────────────────────────────────────────

_ABBREVS = frozenset({
    "fig", "figs", "eq", "eqs", "et", "al", "vs", "approx",
    "cf", "dept", "dr", "prof", "mr", "mrs", "ms", "no", "vol", "pp",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "e.g", "i.e",
})

# Candidate sentence boundary: punctuation + optional quote + whitespace + uppercase/bracket.
_CANDIDATE_SPLIT = re.compile(r'([.!?]["\']?)\s+(?=[A-Z\(\[])')


def split_into_sentences(text: str, min_len: int = 8) -> list[str]:
    """
    Split a paragraph into sentences using regex boundary detection.

    Finds candidate splits at `.`, `!`, `?` followed by whitespace + uppercase
    or bracket. Suppresses false splits after known abbreviations and single
    uppercase initials. Decimals (e.g. 3.14) are already safe because the
    character after the decimal point is a lowercase digit, which fails the
    lookahead `(?=[A-Z\(\[])` — no extra digit check needed.

    Parameters
    ----------
    text    : paragraph text
    min_len : minimum sentence length in characters; fragments strictly shorter
              than this are merged with the previous sentence to avoid stubs
              like "[12]." (6 chars). Default 8 — catches true degenerate
              fragments while preserving legitimate short sentences.

    Returns
    -------
    List of sentence strings, stripped of leading/trailing whitespace.
    """
    text = text.strip()
    if not text:
        return []

    parts: list[str] = []
    prev = 0

    for m in _CANDIDATE_SPLIT.finditer(text):
        boundary_end = m.start() + len(m.group(1))
        candidate = text[prev:boundary_end]

        # Last word before the punctuation — keep raw form for initial check
        raw_last = re.split(r'\s+', candidate.rstrip())[-1].rstrip(".!?\"'")
        last_word = raw_last.lower()

        # Suppress: known abbreviation (et al., Fig., vs., etc.)
        if last_word in _ABBREVS:
            continue
        # Suppress: single uppercase letter — check raw (pre-lower) to catch "J.", "R."
        if len(raw_last) == 1 and raw_last.isupper():
            continue
        # Note: decimal numbers (3.14) are inherently safe — the char after
        # the decimal point is a digit (lowercase in regex terms), so the
        # lookahead (?=[A-Z\(\[]) never fires for mid-number periods.

        parts.append(candidate.strip())
        # Advance prev past the whitespace following the punctuation
        prev = boundary_end + (len(m.group(0)) - len(m.group(1)))

    parts.append(text[prev:].strip())

    sentences: list[str] = []
    for s in parts:
        if not s:
            continue
        if sentences and len(s) < min_len:
            # Merge degenerate stub (e.g. "[12].") into previous sentence
            sentences[-1] = sentences[-1] + " " + s
        else:
            sentences.append(s)

    return sentences if sentences else [text]


def split_paragraphs_to_sentences(
    paragraphs: list[str],
    min_sent_len: int = 8,
) -> tuple[list[str], list[int]]:
    """
    Flatten a list of paragraphs into a list of sentences.

    Parameters
    ----------
    paragraphs   : list of paragraph texts
    min_sent_len : minimum sentence length passed to split_into_sentences

    Returns
    -------
    sentences         : flat list of all sentence strings
    paragraph_indices : paragraph_indices[i] = index of the paragraph that
                        sentence[i] came from. Used to map sentence-level
                        retrieval results back to paragraph level.
    """
    sentences: list[str] = []
    paragraph_indices: list[int] = []

    for para_idx, para in enumerate(paragraphs):
        sents = split_into_sentences(para, min_sent_len)
        sentences.extend(sents)
        paragraph_indices.extend([para_idx] * len(sents))

    return sentences, paragraph_indices


# ── Aggregation: sentence scores → paragraph scores ──────────────────────────

def aggregate_to_paragraph(
    sentence_scores: list[float],
    paragraph_indices: list[int],
    n_paragraphs: int,
    agg: str = "max",
) -> np.ndarray:
    """
    Aggregate per-sentence similarity scores to paragraph level.

    Parameters
    ----------
    sentence_scores   : similarity score per sentence
    paragraph_indices : which paragraph each sentence belongs to
    n_paragraphs      : total number of paragraphs
    agg               : "max" (default) or "mean"

    Returns
    -------
    (n_paragraphs,) float32 array.
    """
    assert agg in ("max", "mean"), f"agg must be 'max' or 'mean', got {agg!r}"
    buckets: list[list[float]] = [[] for _ in range(n_paragraphs)]
    for score, para_idx in zip(sentence_scores, paragraph_indices):
        buckets[para_idx].append(score)

    result = np.zeros(n_paragraphs, dtype=np.float32)
    for i, bucket in enumerate(buckets):
        if bucket:
            result[i] = max(bucket) if agg == "max" else float(np.mean(bucket))
    return result


# ── End-to-end sentence-level recall evaluation ───────────────────────────────

def recall_at_k_sentence_level(
    query_paragraphs: list[str],
    corpus_paragraphs: list[str],
    query_emb_fn,
    corpus_emb_fn,
    correct_paragraph_indices: list[int],
    k_vals: list[int],
    min_sent_len: int = 20,
    agg: str = "max",
) -> dict[int, float]:
    """
    Compute Recall@k using sentence-level retrieval aggregated back to paragraphs.

    For each query paragraph:
      1. Split into sentences → encode with query_emb_fn
      2. For each query sentence, compute max cosine similarity against all corpus sentences
      3. Aggregate sentence scores to paragraph level with max/mean pooling
      4. Check if the correct source paragraph ranks within top-k by aggregated score

    This catches selective plagiarism: even if only one sentence in the query
    paragraph was copied, it will retrieve the correct source paragraph.

    Parameters
    ----------
    query_paragraphs         : paraphrased paragraph texts
    corpus_paragraphs        : source paragraph texts
    query_emb_fn             : callable(texts: list[str]) → np.ndarray (n, d)
    corpus_emb_fn            : callable(texts: list[str]) → np.ndarray (n, d)
    correct_paragraph_indices: ground-truth index in corpus_paragraphs per query
    k_vals                   : list of k values for Recall@k
    min_sent_len             : passed to split_into_sentences
    agg                      : "max" or "mean" for paragraph score aggregation

    Returns
    -------
    {k: recall@k} using sentence-level → paragraph-level aggregation
    """
    corpus_sents, corpus_sent_para_idx = split_paragraphs_to_sentences(
        corpus_paragraphs, min_sent_len
    )
    if not corpus_sents:
        return {k: 0.0 for k in k_vals}

    corpus_sent_embs = corpus_emb_fn(corpus_sents)  # (n_corpus_sents, d)

    hits = {k: 0 for k in k_vals}
    n_evaluated = 0  # only count paragraphs that actually produced sentences

    for q_para, gt_para_idx in zip(query_paragraphs, correct_paragraph_indices):
        q_sents = split_into_sentences(q_para, min_sent_len)
        if not q_sents:
            continue
        n_evaluated += 1

        q_sent_embs = query_emb_fn(q_sents)  # (n_q_sents, d)

        # Max similarity across all query sentences for each corpus sentence
        sent_scores = (corpus_sent_embs @ q_sent_embs.T).max(axis=1)  # (n_corpus_sents,)

        para_scores = aggregate_to_paragraph(
            sent_scores.tolist(),
            corpus_sent_para_idx,
            len(corpus_paragraphs),
            agg=agg,
        )

        max_k = min(max(k_vals), len(para_scores))
        top_para_idx = np.argpartition(para_scores, -max_k)[-max_k:]
        top_para_idx = top_para_idx[np.argsort(para_scores[top_para_idx])[::-1]]

        for k in k_vals:
            if gt_para_idx in top_para_idx[:k]:
                hits[k] += 1

    return {k: hits[k] / n_evaluated if n_evaluated else 0.0 for k in k_vals}
