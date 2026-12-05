"""
Stage 4 — PaperMill full evaluation (local post-processing).

Reads the per-excerpt ModernBERT scores produced by the GPU inference job and
computes all document-level metrics. Text-missing pairs are assigned score=0
(R=0 convention — pipeline coverage issue, not model quality).

This is the system-level evaluation variant. For the model-quality variant
(text-missing pairs omitted), see stage4_papermill_text_only_eval.py.

Prerequisite — download excerpt scores from DBFS after the GPU job finishes:
  databricks fs cp \\
      dbfs:/FileStore/thesis/models/stage4/papermill_stage4_excerpt_scores.parquet \\
      data/results/papermill/papermill_stage4_excerpt_scores.parquet

Inputs (all local):
  data/results/papermill/papermill_stage4_excerpt_scores.parquet  — per-excerpt MB scores
  data/results/papermill/stage1_eval_all_pairs.parquet         — labels + containment

Output:
  data/results/papermill/papermill_stage4_full_eval.json

Run from repo root:
  python scripts/evaluation/local/stage4_papermill_full_eval.py
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import average_precision_score, f1_score, brier_score_loss

ROOT       = Path(__file__).resolve().parents[3]
EXCERPT_P  = ROOT / "data/results/papermill/papermill_stage4_excerpt_scores.parquet"
S1_P       = ROOT / "data/results/papermill/stage1_eval_all_pairs.parquet"
OUT_JSON   = ROOT / "data/results/papermill/papermill_stage4_full_eval.json"

ALPHAS     = [0.3, 0.5, 0.7]
N_BOOT     = 2000
SEED       = 42
ECE_BINS   = 5

rng = np.random.default_rng(SEED)


# ── Helpers ───────────────────────────────────────────────────────────────────

def agg_max(s):      return float(np.max(s))
def agg_mean(s):     return float(np.mean(s))
def agg_topk(s, k):  return float(np.mean(np.sort(s)[::-1][:k]))
def agg_attention(s):
    s = np.array(s, dtype=float)
    w = np.exp(s - s.max()); w /= w.sum()
    return float(np.dot(w, s))


def bootstrap_prauc_ci(y_true, y_score, n=N_BOOT):
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt = y_true[idx]
        if 0 < yt.sum() < len(yt):
            aucs.append(average_precision_score(yt, y_score[idx]))
    aucs = np.array(aucs)
    return round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)


def bootstrap_delta_ci(y_true, score_a, score_b, n=N_BOOT):
    deltas = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt = y_true[idx]
        if 0 < yt.sum() < len(yt):
            deltas.append(
                average_precision_score(yt, score_b[idx]) -
                average_precision_score(yt, score_a[idx])
            )
    deltas = np.array(deltas)
    return (round(float(np.percentile(deltas, 2.5)), 4),
            round(float(np.percentile(deltas, 97.5)), 4),
            round(float(np.mean(deltas > 0)), 4))


def precision_at_k(y_true, y_score, k):
    return round(float(y_true[np.argsort(y_score)[::-1][:k]].sum() / k), 4)


def expected_calibration_error(y_true, y_score, n_bins=ECE_BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_score >= lo) & (y_score <= hi if i == n_bins - 1 else y_score < hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(float(y_score[mask].mean()) - float(y_true[mask].astype(float).mean()))
    return round(float(ece), 4)


def best_macro_f1(y_true, y_score):
    best, best_t = 0.0, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        f = f1_score(y_true, (y_score >= t).astype(int), average="macro", zero_division=0)
        if f > best:
            best, best_t = f, t
    return best, best_t


# ── Load data ─────────────────────────────────────────────────────────────────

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
print(f"  {len(ex):,} excerpts  |  {ex['plag_eid'].nunique()} unique suspicious EIDs")

mb_col = next((c for c in ex.columns if c == "mb_score" or
               ("mb" in c.lower() and "score" in c.lower())), None)
if mb_col is None:
    raise ValueError(f"Cannot find ModernBERT score column. Columns: {list(ex.columns)}")
print(f"  ModernBERT column: '{mb_col}'")

print("Loading Stage 1 pairs...")
s1 = pd.read_parquet(S1_P)[["plag_eid", "src_eid", "label", "containment", "tier"]]
n_pos = int((s1["label"] == 1).sum())
n_neg = int((s1["label"] == 0).sum())
print(f"  {len(s1)} pairs  pos={n_pos}  neg={n_neg}")


# ── Build doc-level results (R=0 for text-missing) ───────────────────────────

print("\nBuilding document-level scores (text-missing → score=0)...")

# Index excerpt scores by (plag_eid, src_eid)
ex_groups = {}
for (pe, se), grp in ex.groupby(["plag_eid", "src_eid"]):
    ex_groups[(int(pe), int(se))] = grp[mb_col].values.astype(float)

doc_results = {}
for _, row in s1.iterrows():
    key = (int(row["plag_eid"]), int(row["src_eid"]))
    doc_results[key] = {
        "label":   int(row["label"]),
        "s1":      float(row["containment"]),
        "tier":    str(row["tier"]) if pd.notna(row["tier"]) else "unknown",
        "scores":  ex_groups.get(key, np.array([])).tolist(),
    }

n_with_text    = sum(1 for v in doc_results.values() if len(v["scores"]) > 0)
n_pos_with_text = sum(1 for v in doc_results.values() if v["label"] == 1 and len(v["scores"]) > 0)
n_pos_missing   = n_pos - n_pos_with_text
print(f"  Pairs with text: {n_with_text}/{len(s1)}  "
      f"|  Positives with text: {n_pos_with_text}/{n_pos}  "
      f"|  Positives missing text (→ score=0): {n_pos_missing}")

labels = np.array([v["label"] for v in doc_results.values()])
s1_vec = np.array([v["s1"]    for v in doc_results.values()])
has_text = np.array([len(v["scores"]) > 0 for v in doc_results.values()])
tier_list = [v["tier"] for v in doc_results.values()]

strategies = {
    "max":   lambda s: agg_max(s)      if len(s) else 0.0,
    "mean":  lambda s: agg_mean(s)     if len(s) else 0.0,
    "top3":  lambda s: agg_topk(s, 3)  if len(s) else 0.0,
    "top5":  lambda s: agg_topk(s, 5)  if len(s) else 0.0,
    "top10": lambda s: agg_topk(s, 10) if len(s) else 0.0,
    "attn":  lambda s: agg_attention(s) if len(s) else 0.0,
}


# ── Stage 1 alone ─────────────────────────────────────────────────────────────

pr_s1   = float(average_precision_score(labels, s1_vec))
ci_s1   = bootstrap_prauc_ci(labels, s1_vec)
f1_s1, _= best_macro_f1(labels, s1_vec)
brier_s1= float(brier_score_loss(labels, s1_vec))
ece_s1  = expected_calibration_error(labels, s1_vec)
patk_s1 = {"p@5":  precision_at_k(labels, s1_vec, 5),
            "p@10": precision_at_k(labels, s1_vec, 10),
            "p@20": precision_at_k(labels, s1_vec, 20)}
print(f"\n  Stage 1 alone: PR-AUC={pr_s1:.4f} CI=[{ci_s1[0]},{ci_s1[1]}]  "
      f"F1={f1_s1:.4f}  Brier={brier_s1:.4f}  ECE={ece_s1:.4f}")


# ── Stage 4 strategies ────────────────────────────────────────────────────────

print("\nComputing Stage 4 strategies...")
strat_results = {}
for name, fn in strategies.items():
    s4_vec  = np.array([fn(v["scores"]) for v in doc_results.values()])
    pr_s4   = float(average_precision_score(labels, s4_vec))
    ci_s4   = bootstrap_prauc_ci(labels, s4_vec)
    f1_s4, _= best_macro_f1(labels, s4_vec)
    brier_s4= float(brier_score_loss(labels, s4_vec))
    ece_s4  = expected_calibration_error(labels, s4_vec)

    fusion = {}
    for alpha in ALPHAS:
        # alpha = weight of Stage 4 score
        fused      = alpha * s4_vec + (1 - alpha) * s1_vec
        pr_fus     = float(average_precision_score(labels, fused))
        ci_fus     = bootstrap_prauc_ci(labels, fused)
        f1_fus, _  = best_macro_f1(labels, fused)
        brier_fus  = float(brier_score_loss(labels, fused))
        dlo, dhi, p_pos = bootstrap_delta_ci(labels, s4_vec, fused)
        fusion[f"alpha_{alpha}"] = {
            "pr_auc":        round(pr_fus,   4),
            "ci95":          list(ci_fus),
            "best_f1":       round(f1_fus,   4),
            "brier":         round(brier_fus, 4),
            "ece":           expected_calibration_error(labels, fused),
            "p_at_k":        {"p@5":  precision_at_k(labels, fused,  5),
                              "p@10": precision_at_k(labels, fused, 10),
                              "p@20": precision_at_k(labels, fused, 20)},
            "delta_ci95":    [dlo, dhi],
            "p_improvement": p_pos,
        }

    strat_results[name] = {
        "pr_auc":  round(pr_s4,   4),
        "ci95":    list(ci_s4),
        "best_f1": round(f1_s4,   4),
        "brier":   round(brier_s4, 4),
        "ece":     ece_s4,
        "p_at_k":  {"p@5":  precision_at_k(labels, s4_vec,  5),
                    "p@10": precision_at_k(labels, s4_vec, 10),
                    "p@20": precision_at_k(labels, s4_vec, 20)},
        "fusion":  fusion,
    }
    print(f"  {name:<6}  PR-AUC={pr_s4:.4f} CI=[{ci_s4[0]},{ci_s4[1]}]  F1={f1_s4:.4f}  "
          f"fused@α=0.3={fusion['alpha_0.3']['pr_auc']:.4f}")


# ── Complementarity analysis ──────────────────────────────────────────────────

print("\nComplementarity analysis...")

s4_max_vec = np.array([strategies["max"](v["scores"]) for v in doc_results.values()])
best_t_max, _ = (lambda bv: (bv[1], bv[0]))(
    max((f1_score(labels, (s4_max_vec >= t).astype(int), average="macro", zero_division=0), t)
        for t in np.linspace(0.05, 0.95, 19))
)
preds_s4   = (s4_max_vec >= best_t_max).astype(int)

fn_mask = (labels == 1) & (preds_s4 == 0)
tp_mask = (labels == 1) & (preds_s4 == 1)
fp_mask = (labels == 0) & (preds_s4 == 1)

fn_containments = s1_vec[fn_mask]
tp_containments = s1_vec[tp_mask]
fp_containments = s1_vec[fp_mask]

print(f"  Max strategy (t={best_t_max:.2f}): "
      f"TP={tp_mask.sum()}  FN={fn_mask.sum()}  FP={fp_mask.sum()}")

RESCUE_THETAS = [0.05, 0.10, 0.15, 0.20]
ers_by_theta = {
    f"theta_{theta}": round(float(np.mean(fn_containments > theta)), 4)
    if len(fn_containments) > 0 else 0.0
    for theta in RESCUE_THETAS
}

fp_tier = {"easy": 0, "medium": 0, "hard": 0, "positive": 0, "unknown": 0}
for i, is_fp in enumerate(fp_mask):
    if is_fp:
        t = tier_list[i]
        fp_tier[t if t in fp_tier else "unknown"] += 1

tm_containments = s1_vec[(labels == 1) & (~has_text)].tolist()

fusion_rescue = {}
text_missing_rescued = {}
THRESHOLDS = np.linspace(0.05, 0.95, 19)
for alpha in ALPHAS:
    fused_vec = alpha * s4_max_vec + (1 - alpha) * s1_vec
    best_ft = max(THRESHOLDS,
                  key=lambda t: f1_score(labels, (fused_vec >= t).astype(int),
                                         average="macro", zero_division=0))
    fp_fused = (fused_vec >= best_ft).astype(int)
    fusion_rescue[f"alpha_{alpha}"] = {
        "threshold": round(float(best_ft), 2),
        "rescued":   int(((preds_s4 == 0) & (labels == 1) & (fp_fused == 1)).sum()),
        "lost":      int(((preds_s4 == 1) & (labels == 1) & (fp_fused == 0)).sum()),
        "new_fp":    int(((preds_s4 == 0) & (labels == 0) & (fp_fused == 1)).sum()),
        "net_rescue":int(((preds_s4 == 0) & (labels == 1) & (fp_fused == 1)).sum()) -
                     int(((preds_s4 == 1) & (labels == 1) & (fp_fused == 0)).sum()),
    }
    text_missing_rescued[f"alpha_{alpha}"] = int(
        ((~has_text) & (labels == 1) & (fp_fused == 1)).sum()
    )

mw_stat, mw_pval, mw_dir = None, None, "n/a (no FNs or TPs)"
if len(fn_containments) > 0 and len(tp_containments) > 0:
    mw_stat, mw_pval = mannwhitneyu(fn_containments, tp_containments, alternative="greater")
    mw_stat  = round(float(mw_stat), 3)
    mw_pval  = round(float(mw_pval), 4)
    mw_dir   = "FN containment > TP containment (one-sided)"

pos_s1 = s1_vec[labels == 1]
pos_s4 = s4_max_vec[labels == 1]
rho, rho_pval = (None, None)
if len(pos_s1) > 2:
    rho, rho_pval = spearmanr(pos_s1, pos_s4)
    rho, rho_pval = round(float(rho), 3), round(float(rho_pval), 3)

complementarity = {
    "text_missing_positives": {
        "n_with_text":      n_pos_with_text,
        "n_without_text":   n_pos_missing,
        "containments":     [round(x, 3) for x in tm_containments],
        "mean_containment": round(float(np.mean(tm_containments)), 3) if tm_containments else None,
    },
    "error_rescue_rate": {
        "strategy":        "max",
        "threshold":       round(float(best_t_max), 2),
        "n_fn":            int(fn_mask.sum()),
        "n_tp":            int(tp_mask.sum()),
        "fn_containments": [round(x, 3) for x in fn_containments.tolist()],
        "mean_fn_s1":      round(float(fn_containments.mean()), 4) if len(fn_containments) else None,
        "mean_tp_s1":      round(float(tp_containments.mean()), 4) if len(tp_containments) else None,
        "ers_curve":       ers_by_theta,
        "mannwhitney_u": {
            "statistic":    mw_stat,
            "pval_greater": mw_pval,
            "hypothesis":   mw_dir,
        },
    },
    "fp_tier_breakdown":    fp_tier,
    "fusion_rescue":        fusion_rescue,
    "text_missing_rescued": text_missing_rescued,
    "sstruct_s4_spearman": {
        "rho": rho, "pval": rho_pval,
        "n_positives": int((labels == 1).sum()),
        "interpretation": (
            "complementary" if rho is not None and abs(rho) < 0.4 else
            "correlated"    if rho is not None and abs(rho) > 0.6 else "moderate"
        ),
    },
}


# ── Save ──────────────────────────────────────────────────────────────────────

result = {
    "evaluation_variant":  "full_system_level",
    "note": (
        "All pairs evaluated. Text-missing pairs assigned Stage 4 score=0 (R=0 "
        "convention — reflects real pipeline coverage gaps). "
        "For model-quality view, see papermill_stage4_text_only_eval.json."
    ),
    "n_total":             len(labels),
    "n_pos":               int(labels.sum()),
    "n_neg":               int((labels == 0).sum()),
    "n_pairs_with_text":   n_with_text,
    "n_pos_with_text":     n_pos_with_text,
    "n_pos_missing_text":  n_pos_missing,
    "stage1_pr_auc":       round(pr_s1,    4),
    "stage1_best_f1":      round(f1_s1,    4),
    "stage1_brier":        round(brier_s1, 4),
    "stage1_ece":          ece_s1,
    "stage1_p_at_k":       patk_s1,
    "stage4":              strat_results,
    "complementarity":     complementarity,
}

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_JSON, "w") as f:
    json.dump(result, f, indent=2)

print(f"\nSaved: {OUT_JSON}")
print(f"\n{'='*60}")
print(f"FULL SYSTEM-LEVEL: {n_pos} pos / {n_neg} neg / {len(labels)} total")
print(f"  ({n_pos_missing} positives have no text → score=0)")
print(f"{'='*60}")
print(f"  Stage 1 alone      PR-AUC = {pr_s1:.4f}")
print(f"  Stage 4 max        PR-AUC = {strat_results['max']['pr_auc']}")
print(f"  Stage 4 top-10     PR-AUC = {strat_results['top10']['pr_auc']}")
a03 = strat_results['top10']['fusion']['alpha_0.3']
print(f"  Fusion top10+S1 α=0.3  PR-AUC = {a03['pr_auc']}  F1 = {a03['best_f1']}")
