"""
Reference-list similarity measures for Stage 1 structural prior evaluation.

All measures operate on sets of BibDB EIDs (int64) representing the normalised
reference lists of two documents A (candidate source) and B (suspected plagiarist).

Return value convention
-----------------------
Two distinct cases require different sentinel values:

  0.0  — the metric IS defined and equals zero.
         Example: jaccard(∅, ∅) = 0 because |A∩B|/|A∪B| = 0/0 is treated as 0
         by convention (two papers with no references share nothing). Returning
         float('nan') would be wrong here — zero IS the answer.

  nan  — the metric CANNOT be computed due to missing data.
         Example: citation_year_kl_div returns nan when pub_year data is absent
         for all referenced EIDs. The metric is undefined, not zero.

Callers should filter on `x == x` (nan-check) before aggregation, and should
NOT treat 0.0 as "no data" — it means genuine zero overlap.

References
----------
Kessler 1963 : Bibliographic coupling — original formulation of Jaccard over reference lists.
Gipp 2011    : Citation-based plagiarism detection — empirical validation and edge cases.
Alzahrani 2012 : Survey of plagiarism detection methods including structural signals.
This thesis  : Weighted Jaccard (novel); directional overlap interpretation for plagiarism;
               LCS ratio; rare citation bonus.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence


class Scores(NamedTuple):
    jaccard: float
    containment: float
    overlap_a_to_b: float          # fraction of A's refs that appear in B
    overlap_b_to_a: float          # fraction of B's refs that appear in A
    weighted_jaccard: float
    n_refs_a: int
    n_refs_b: int
    n_shared: int
    n_refs_union: int              # |A ∪ B| — needed for Jaccard denominator inspection
    ref_ids_shared: frozenset      # actual shared EIDs — for qualitative inspection
    fallback_pct: float            # fraction of union refs using citation-count fallback
    # New measures — default to nan/0 so existing call sites need no changes
    lcs_ratio: float = float("nan")
    rare_overlap_count: int = 0
    rare_overlap_frac: float = 0.0


def jaccard(A: set[int], B: set[int]) -> float:
    """
    Symmetric Jaccard similarity over reference sets.

    S_Jaccard(A, B) = |A ∩ B| / |A ∪ B|

    Penalises asymmetric reference lists: if B is a small source paper absorbed into
    a much larger plagiarised document A, the large union denominator suppresses the
    score even when overlap is meaningful. Use containment() for the plagiarism case.
    """
    union = len(A | B)
    return len(A & B) / union if union else 0.0


def containment(A: set[int], B: set[int]) -> float:
    """
    Containment coefficient — primary measure for asymmetric plagiarism.

    S_containment(A, B) = |A ∩ B| / min(|A|, |B|)

    When a plagiarist absorbs a smaller source paper into a larger document, the
    source's reference list is often a near-subset of the plagiarist's. Jaccard
    penalises this asymmetry; containment does not. Empirically: our corpus shows
    plag papers have 50–98 refs while their sources have 4–6 refs — containment
    reaches 1.0 (all source refs retained) where Jaccard is only 0.02–0.10.

    Data observation: pairs (50,5) and (53,60) from the PaperMill dataset show
    containment=1.0 and containment=0.32 respectively, consistent with the two
    distinct plagiarism patterns: full absorption vs. partial synthesis.
    """
    denom = min(len(A), len(B))
    return len(A & B) / denom if denom else 0.0


def directional_overlap(A: set[int], B: set[int]) -> tuple[float, float]:
    """
    Directed overlap coefficients in both directions.

    S_overlap(A→B) = |A ∩ B| / |A|  — what fraction of A's refs appear in B
    S_overlap(B→A) = |A ∩ B| / |B|  — what fraction of B's refs appear in A

    Interpretation for plagiarism: if overlap(plag→src) is high, the suspected
    plagiarist retained most of the source's references. If overlap(src→plag) is
    low, the source has many additional references not found in the plagiarised
    version — consistent with selective copying. The asymmetry between the two
    directions is a diagnostic signal for the copying direction.
    """
    inter = len(A & B)
    ov_a_to_b = inter / len(A) if A else 0.0
    ov_b_to_a = inter / len(B) if B else 0.0
    return ov_a_to_b, ov_b_to_a


def weighted_jaccard(
    A: set[int],
    B: set[int],
    cite_counts: dict[int, int],
    fallback: float,
) -> tuple[float, float]:
    """
    Weighted Jaccard with inverse-log citation-count weighting (novel contribution).

    w(r) = 1 / log(1 + citation_count(r))

    S_weighted(A, B) = Σ_{r∈U} min(w_A(r), w_B(r)) / Σ_{r∈U} max(w_A(r), w_B(r))

    where w_A(r) = w(r) if r ∈ A else 0, and U = A ∪ B. This reduces to:
    numerator   = Σ_{r ∈ A∩B} w(r)
    denominator = Σ_{r ∈ A∪B} w(r)

    Motivation: if two papers both cite a paper with 100,000 citations (e.g., a
    landmark methods paper), this tells us very little about intentional copying.
    If they both cite a niche paper with 12 citations, this is a much stronger
    signal of structural copying. The log dampening prevents extreme downweighting
    of very highly-cited refs (log scale compresses the citation distribution,
    which is heavy-tailed).

    Returns
    -------
    (score, fallback_pct)
        score       : weighted Jaccard ∈ [0, 1]
        fallback_pct: fraction of union refs using fallback weight (data quality flag)
    """
    U = A | B
    if not U:
        return 0.0, 0.0

    # Compute weight for each unique ref in U exactly once using an explicit loop.
    # The previous implementation used a closure with `nonlocal n_fallback` inside
    # a dict comprehension — fragile: relies on CPython's left-to-right evaluation
    # order of dict comprehensions, not guaranteed by the language spec.
    weights: dict[int, float] = {}
    n_fallback = 0
    for r in U:
        c = cite_counts.get(r)
        if c is not None and c > 0:
            weights[r] = 1.0 / math.log(1 + c)
        else:
            weights[r] = fallback
            n_fallback += 1

    numerator   = sum(weights[r] for r in A & B)
    denominator = sum(weights.values())

    score        = numerator / denominator if denominator else 0.0
    fallback_pct = n_fallback / len(U)
    return score, fallback_pct


def lcs_ratio(A: Sequence[int], B: Sequence[int]) -> float:
    """
    Longest Common Subsequence ratio on ordered reference lists (novel contribution).

    lcs_ratio(A, B) = LCS(A, B) / min(|A|, |B|)

    Set-based measures (Jaccard, containment) treat reference lists as unordered bags.
    However, plagiarists who copy-paste a reference section preserve the ordering of
    the original list — they may prepend or append their own refs, but the copied
    subset retains the source order. LCS captures this ordered copying pattern that
    Jaccard cannot detect.

    Example: if A = [r1, r2, r3, r4, r5] and B = [r0, r1, r2, r3, r6, r7], then
    LCS = [r1, r2, r3] (length 3), while Jaccard = 3/7 ≈ 0.43.
    The LCS signal is stronger when the shared subsequence is contiguous.

    Implementation: O(mn) DP with O(min(m,n)) rolling-array space.

    Parameters
    ----------
    A, B : ordered reference lists (list[int] or any Sequence[int])

    Returns
    -------
    lcs_ratio ∈ [0, 1]; 0.0 if either list is empty
    """
    m, n = len(A), len(B)
    if m == 0 or n == 0:
        return 0.0

    # Ensure we iterate over the shorter sequence in the inner loop (space opt)
    if m < n:
        A, B = B, A
        m, n = n, m

    prev = [0] * (n + 1)
    for a in A:
        curr = [0] * (n + 1)
        for j, b in enumerate(B, 1):
            curr[j] = prev[j - 1] + 1 if a == b else max(curr[j - 1], prev[j])
        prev = curr

    return prev[n] / min(m, n)


def rare_overlap(
    A: set[int],
    B: set[int],
    cite_counts: dict[int, int],
    threshold: int = 10,
) -> tuple[int, float]:
    """
    Count shared references that are rare (cite_count ≤ threshold).

    Motivation: sharing a highly-cited landmark paper (e.g. 50,000 citations) is
    commonplace in a field. Sharing a paper with 3 citations is near-impossible
    by coincidence — it is a strong fingerprint of direct copying. Weighted Jaccard
    downweights these globally via a continuous function; rare_overlap counts only
    the extreme tail as a discrete, interpretable signal.

    Note: the PaperMill empirical finding that Weighted Jaccard < Jaccard (shared refs
    are predominantly high-citation) means rare_overlap will be low for PaperMill pairs
    — that IS the finding. For other plagiarism patterns (niche domain copying),
    rare_overlap should discriminate better.

    Parameters
    ----------
    threshold : cite_count ≤ threshold → rare (default 10)

    Returns
    -------
    (rare_count, rare_frac)
        rare_count : number of shared EIDs with cite_count ≤ threshold
        rare_frac  : rare_count / min(|A|, |B|) — normalised containment variant
    """
    shared = A & B
    # Only count EIDs where we have citation data AND the count is ≤ threshold.
    # EIDs absent from cite_counts are treated as UNKNOWN, not as cite_count=0.
    # The previous `cite_counts.get(r, 0) <= threshold` would silently count
    # any untracked EID as ultra-rare — misleading for datasets with partial coverage.
    rare_count = sum(
        1 for r in shared
        if (c := cite_counts.get(r)) is not None and c <= threshold
    )
    denom = min(len(A), len(B))
    return rare_count, (rare_count / denom if denom else 0.0)


def citation_year_kl_div(
    A: set[int],
    B: set[int],
    pub_years: dict[int, int],
    eps: float = 1e-9,
) -> float:
    """
    Symmetric KL divergence between the citation-year distributions of A and B.

    Each paper's reference list has a publication-year distribution. A plagiarist who
    copies references from an earlier paper will share its temporal footprint. A paper
    legitimately in the same field may cite different eras of the same domain.

    KL_sym(P || Q) = 0.5 * [KL(P || Q) + KL(Q || P)]

    where P and Q are the normalised year-frequency distributions of A and B
    (smoothed with eps to handle zero bins). Lower divergence = more similar
    citation age profiles = stronger signal.

    Parameters
    ----------
    pub_years : mapping EID → publication year (from BibDB pub_year column)
    eps       : Laplace smoothing to avoid log(0)

    Returns
    -------
    KL_sym ≥ 0; 0.0 means identical year distributions; float('nan') if data missing
    """
    years_a = [pub_years[r] for r in A if r in pub_years]
    years_b = [pub_years[r] for r in B if r in pub_years]
    if not years_a or not years_b:
        return float("nan")

    all_years = sorted(set(years_a) | set(years_b))
    count_a = {y: 0 for y in all_years}
    count_b = {y: 0 for y in all_years}
    for y in years_a:
        count_a[y] += 1
    for y in years_b:
        count_b[y] += 1

    # Normalise to probability distributions with eps smoothing
    total_a = sum(count_a.values()) + eps * len(all_years)
    total_b = sum(count_b.values()) + eps * len(all_years)
    p = [(count_a[y] + eps) / total_a for y in all_years]
    q = [(count_b[y] + eps) / total_b for y in all_years]

    kl_pq = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    kl_qp = sum(qi * math.log(qi / pi) for pi, qi in zip(p, q))
    return 0.5 * (kl_pq + kl_qp)


def all_measures(
    A: set[int],
    B: set[int],
    cite_counts: dict[int, int],
    fallback: float,
    min_ref_count: int = 5,
    A_ord: Sequence[int] | None = None,
    B_ord: Sequence[int] | None = None,
    rarity_threshold: int = 10,
) -> Scores:
    """
    Compute all Stage 1 similarity measures in a single pass.

    Parameters
    ----------
    A, B              : normalised reference sets for the two documents
    cite_counts       : mapping EID → citation_count (from BibDB)
    fallback          : weight to use when citation_count is unknown
    min_ref_count     : threshold for the short-reference-list flag
    A_ord, B_ord      : ordered reference lists for LCS computation (optional).
                        If None, lcs_ratio is set to float('nan').
                        Pass the raw BibDB citations arrays (list[int]) to enable LCS.
    rarity_threshold  : cite_count ≤ this → "rare" reference (for rare_overlap)

    Returns
    -------
    Scores namedtuple with all measures and metadata.
    """
    inter_set    = A & B
    inter        = len(inter_set)
    ov_ab, ov_ba = directional_overlap(A, B)
    wjacc, fb_pct = weighted_jaccard(A, B, cite_counts, fallback)
    rare_count, rare_frac = rare_overlap(A, B, cite_counts, rarity_threshold)

    lcs = (
        lcs_ratio(A_ord, B_ord)
        if A_ord is not None and B_ord is not None
        else float("nan")
    )

    return Scores(
        jaccard          = jaccard(A, B),
        containment      = containment(A, B),
        overlap_a_to_b   = ov_ab,
        overlap_b_to_a   = ov_ba,
        weighted_jaccard = wjacc,
        n_refs_a         = len(A),
        n_refs_b         = len(B),
        n_shared         = inter,
        n_refs_union     = len(A | B),
        ref_ids_shared   = frozenset(inter_set),
        fallback_pct     = fb_pct,
        lcs_ratio        = lcs,
        rare_overlap_count = rare_count,
        rare_overlap_frac  = rare_frac,
    )
