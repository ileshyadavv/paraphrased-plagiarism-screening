"""
Stage 4 — PaperMill text-only evaluation (local post-processing).

Research question answered here:
  "Among document pairs where Stage 4 can actually score (full text available),
   how well does it perform?"

This is SEPARATE from the full system-level evaluation in papermill_stage4_full_eval.json,
which includes text-missing positives forced to score=0 (a pipeline coverage issue,
not a model quality issue). This script answers the model-quality question.

Prerequisite — download the excerpt scores parquet from DBFS:
  databricks fs cp \
      dbfs:/FileStore/thesis/models/stage4/papermill_stage4_excerpt_scores.parquet \
      data/results/papermill/papermill_stage4_excerpt_scores.parquet

Inputs (all local):
  data/results/papermill/papermill_stage4_excerpt_scores.parquet  — per-excerpt MB scores
  data/results/papermill/stage1_eval_all_pairs.parquet         — labels + containment

Output:
  data/results/papermill/papermill_stage4_text_only_eval.json

Run from repo root:
  python scripts/evaluation/local/stage4_papermill_text_only_eval.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, brier_score_loss

ROOT       = Path(__file__).resolve().parents[3]
EXCERPT_P  = ROOT / "data/results/papermill/papermill_stage4_excerpt_scores.parquet"
S1_P       = ROOT / "data/results/papermill/stage1_eval_all_pairs.parquet"
OUT_JSON   = ROOT / "data/results/papermill/papermill_stage4_text_only_eval.json"

TOP_K      = 10
ALPHAS     = [0.3, 0.5, 0.7]
N_BOOT     = 2000
SEED       = 42
ECE_BINS   = 5   # same as full eval (underpowered but consistent)

rng = np.random.default_rng(SEED)


def best_f1(y_true, scores):
    """F1 at best threshold (sweep)."""
    best, best_t = 0.0, 0.5
    for t in np.linspace(0.01, 0.99, 200):
        f = f1_score(y_true, (scores >= t).astype(int), zero_division=0)
        if f > best:
            best, best_t = f, t
    return best, best_t


def boot_prauc(y_true, scores, n=N_BOOT):
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y_true[idx], scores[idx]))
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def p_improve(scores_a, scores_b, y_true, n=N_BOOT):
    """Bootstrap P(PR-AUC(a) > PR-AUC(b))."""
    wins = 0
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        pa = average_precision_score(y_true[idx], scores_a[idx])
        pb = average_precision_score(y_true[idx], scores_b[idx])
        if pa > pb:
            wins += 1
    return wins / n


def p_at_k(y_true, scores, k):
    top_idx = np.argsort(scores)[::-1][:k]
    return float(y_true[top_idx].sum() / k)


def expected_calibration_error(y_true, y_score, n_bins=ECE_BINS):
    """ECE with uniform probability bins. n_bins=5 matches full eval."""
    ece, n = 0.0, len(y_true)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (y_score >= lo) & (y_score < hi)
        if mask.sum() == 0:
            continue
        bin_conf = y_score[mask].mean()
        bin_acc  = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return round(float(ece), 4)


def agg_attention(s):
    s = np.array(s, dtype=float)
    w = np.exp(s - s.max()); w /= w.sum()
    return float(np.dot(w, s))


# ── Load data ────────────────────────────────────────────────────────────────

if not EXCERPT_P.exists():
    raise FileNotFoundError(
        f"Missing: {EXCERPT_P}\n"
        "Download from DBFS first:\n"
        "  databricks fs cp dbfs:/FileStore/thesis/models/stage4/"
        "papermill_stage4_excerpt_scores.parquet "
        "data/results/papermill/papermill_stage4_excerpt_scores.parquet"
    )

print("Loading excerpt scores...")
ex = pd.read_parquet(EXCERPT_P)
print(f"  {len(ex):,} excerpts across {ex['plag_eid'].nunique()} unique suspicious EIDs")

print("Loading Stage 1 pairs...")
s1 = pd.read_parquet(S1_P)[["plag_eid", "src_eid", "label", "containment"]]

# ── Aggregate excerpt scores to document level ────────────────────────────────

print("\nAggregating to document level...")

# ex must have: plag_eid, src_eid, label, s1_score, mb_score (or similar)
# Detect the ModernBERT score column name
mb_col = next((c for c in ex.columns if "mb" in c.lower() or "prob" in c.lower()
               or "score" in c.lower() and c not in ("e5_sim", "s1_score")), None)
if mb_col is None:
    raise ValueError(f"Cannot find ModernBERT score column. Columns: {list(ex.columns)}")
print(f"  ModernBERT score column: '{mb_col}'")

doc_rows = []
for (plag_eid, src_eid), grp in ex.groupby(["plag_eid", "src_eid"]):
    s = grp[mb_col].values
    label = int(grp["label"].iloc[0])
    s1_score = float(grp["s1_score"].iloc[0]) if "s1_score" in grp.columns else np.nan

    # If s1_score not in excerpt file, look it up from stage1 parquet
    if np.isnan(s1_score):
        match = s1[(s1["plag_eid"] == plag_eid) & (s1["src_eid"] == src_eid)]
        s1_score = float(match["containment"].iloc[0]) if len(match) else 0.0

    ss = np.sort(s)[::-1]
    doc_rows.append({
        "plag_eid":     plag_eid,
        "src_eid":      src_eid,
        "label":        label,
        "s1_score":     s1_score,
        "score_max":    float(np.max(s)),
        "score_mean":   float(np.mean(s)),
        "score_top3":   float(np.mean(ss[:3])),
        "score_top5":   float(np.mean(ss[:5])),
        "score_top10":  float(np.mean(ss[:TOP_K])),
        "score_attn":   agg_attention(s),
        "n_excerpts":   len(s),
    })

doc_df = pd.DataFrame(doc_rows)
n_pos = int(doc_df["label"].sum())
n_neg = int((doc_df["label"] == 0).sum())
n_total = len(doc_df)

print(f"  Text-only subset: {n_total} pairs  |  pos={n_pos}  neg={n_neg}")

y      = doc_df["label"].values.astype(int)
s_max  = doc_df["score_max"].values
s_mean = doc_df["score_mean"].values
s_top3 = doc_df["score_top3"].values
s_top5 = doc_df["score_top5"].values
s_top  = doc_df["score_top10"].values
s_attn = doc_df["score_attn"].values
s1_v   = doc_df["s1_score"].values


# ── Compute metrics ───────────────────────────────────────────────────────────

def eval_strategy(scores):
    sc = np.clip(scores, 0, 1)
    pr = float(average_precision_score(y, sc))
    ci_lo, ci_hi = boot_prauc(y, sc)
    f1_val, thr  = best_f1(y, sc)
    brier        = float(brier_score_loss(y, sc))
    ece          = expected_calibration_error(y, sc)
    pat5         = p_at_k(y, sc, 5)
    pat10        = p_at_k(y, sc, 10)
    return {
        "pr_auc":    round(pr, 4),
        "ci95":      [round(ci_lo, 4), round(ci_hi, 4)],
        "best_f1":   round(f1_val, 4),
        "threshold": round(thr, 3),
        "brier":     round(brier, 4),
        "ece":       ece,
        "p@5":       pat5,
        "p@10":      pat10,
    }


results = {}

# Stage 1 alone (on text-only subset)
results["stage1_alone"] = eval_strategy(s1_v)

# Stage 4 strategies — same set as full eval
for name, s in [("max", s_max), ("mean", s_mean),
                ("top3", s_top3), ("top5", s_top5),
                ("top10", s_top), ("attn", s_attn)]:
    res = eval_strategy(s)
    res["fusion"] = {}
    for alpha in ALPHAS:
        # alpha = weight of Stage 4 score (matches full-eval convention)
        fused = alpha * s + (1 - alpha) * s1_v
        fres  = eval_strategy(fused)
        fres["p_improve_vs_s1"] = round(p_improve(fused, s1_v, y), 4)
        res["fusion"][f"alpha_{alpha}"] = fres
    results[name] = res

# ── Spearman ρ(S1, Stage4_max) ───────────────────────────────────────────────
pos_mask = y == 1
rho, pval = stats.spearmanr(s1_v[pos_mask], s_max[pos_mask])
results["spearman_s1_s4max_positives"] = {
    "rho": round(float(rho), 4), "pval": round(float(pval), 4),
    "n": int(pos_mask.sum()),
}

# ── Build output ──────────────────────────────────────────────────────────────

out = {
    "evaluation_variant": "text_only",
    "note": (
        "Evaluation restricted to document pairs where full text is available "
        "for BOTH papers. Text-missing pairs are omitted entirely (not scored as 0). "
        "Answers RQ4 model-quality question independently of pipeline coverage."
    ),
    "n_total":          n_total,
    "n_pos":            n_pos,
    "n_neg":            n_neg,
    "n_total_full":     int(len(s1)),
    "n_pos_omitted":    int(s1["label"].sum()) - n_pos,
    "top_k":            TOP_K,
    "results":          results,
}

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)

print(f"\nSaved: {OUT_JSON}")
print(f"\n{'='*60}")
print(f"TEXT-ONLY SUBSET: {n_pos} pos / {n_neg} neg / {n_total} total")
print(f"{'='*60}")
print(f"  Stage 1 alone      PR-AUC = {results['stage1_alone']['pr_auc']}")
print(f"  Stage 4 max        PR-AUC = {results['max']['pr_auc']}")
print(f"  Stage 4 top-10     PR-AUC = {results['top10']['pr_auc']}")
a03 = results['top10']['fusion']['alpha_0.3']
print(f"  Fusion top10+S1 α=0.3  PR-AUC = {a03['pr_auc']}  "
      f"F1 = {a03['best_f1']}  p_improve = {a03['p_improve_vs_s1']}")
print(f"(Difference vs system-level = text-missing positives scored 0 in full eval)")
