"""
Stage 4 — PaperMill eval with PAN-trained ModernBERT (RQ3.4 cross-domain).

Reuses the Stage 2 aligned pairs already on DBFS from stage4_papermill_full_eval.py
(papermill_stage4_excerpt_scores.parquet). Only Stage 3 scoring changes — the
PAN-trained checkpoint replaces the Fake-Papers-trained one.

Why this matters: PaperMill is real-world FullTextStore biology text. PAN is arXiv
physics/CS/maths. If PAN-trained → PaperMill PR-AUC collapses (as it did on Fake
Papers, PR-AUC=0.197), it confirms the asymmetric transfer finding is not
specific to the synthetic test set.

Inputs (must exist on DBFS):
  /dbfs/FileStore/thesis/models/stage4/papermill_stage4_excerpt_scores.parquet
      Pre-aligned excerpt pairs from stage4_papermill_full_eval.py.
      Schema: pair_idx, plag_eid, src_eid, label, s1_score, query_text,
              source_text, e5_sim, mb_score (FP-trained; ignored here).
  /dbfs/FileStore/thesis/data/stage4/stage1_scores.parquet
      Stage 1 containment scores for all 124 pairs.

Outputs:
  /dbfs/FileStore/thesis/models/stage4/papermill_pan_stage4_full_eval.json
      Same schema as papermill_stage4_full_eval.json; key added: "model_key".

After the run:
  databricks fs cp \\
      dbfs:/FileStore/thesis/models/stage4/papermill_pan_stage4_full_eval.json \\
      data/results/papermill/papermill_pan_stage4_full_eval.json
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.49,<5.0", "scikit-learn>=1.4", "polars>=1.0",
    "scipy>=1.11", "-q"])

import json, os
import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import average_precision_score, f1_score

# ── Paths ─────────────────────────────────────────────────────────────────────
EXCERPT_PATH = "/dbfs/FileStore/thesis/models/stage4/papermill_stage4_excerpt_scores.parquet"
S1_PATH      = "/dbfs/FileStore/thesis/data/stage4/stage1_scores.parquet"
PAN_CKPT     = "/dbfs/FileStore/thesis/models/stage3/modernbert-pan-best"
OUT_DIR      = "/dbfs/FileStore/thesis/models/stage4"
OUT_JSON     = f"{OUT_DIR}/papermill_pan_stage4_full_eval.json"

MB_BATCH   = 16
MAX_LENGTH = 512
ALPHAS     = [0.3, 0.5, 0.7]
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}  |  checkpoint: {PAN_CKPT}")

# ── Aggregation helpers ───────────────────────────────────────────────────────
def agg_max(s):       return float(np.max(s))
def agg_mean(s):      return float(np.mean(s))
def agg_topk(s, k):   return float(np.mean(np.sort(s)[::-1][:k]))
def agg_attention(s):
    s = np.array(s, dtype=float)
    w = np.exp(s - s.max()); w /= w.sum()
    return float(np.dot(w, s))

# ── Load pre-aligned excerpt pairs (Stage 2 already done) ────────────────────
print("\nLoading pre-aligned excerpt pairs from DBFS...")
aligned_df = pl.read_parquet(EXCERPT_PATH)
print(f"  {len(aligned_df):,} excerpt pairs  |  columns: {aligned_df.columns}")

print("\nLoading Stage 1 eval pairs...")
s1_df = pl.read_parquet(S1_PATH)
print(f"  {len(s1_df)} doc pairs  pos={(s1_df['label']==1).sum()}  neg={(s1_df['label']==0).sum()}")

# ── Stage 3: re-score with PAN-trained ModernBERT ────────────────────────────
print(f"\n=== Stage 3: scoring with PAN-trained ModernBERT ===")
tokenizer = AutoTokenizer.from_pretrained(PAN_CKPT)
mb_model  = (
    AutoModelForSequenceClassification
    .from_pretrained(PAN_CKPT, attn_implementation="eager")
    .eval().to(DEVICE)
)
print(f"  Loaded  |  {len(aligned_df):,} excerpts  |  batch={MB_BATCH}")

texts_q   = aligned_df["query_text"].to_list()
texts_s   = aligned_df["source_text"].to_list()
all_probs = []
for i in range(0, len(texts_q), MB_BATCH):
    enc = tokenizer(
        texts_q[i:i+MB_BATCH], texts_s[i:i+MB_BATCH],
        truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt",
    ).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(mb_model(**enc).logits.float(), dim=-1)[:, 1]
    all_probs.extend(probs.cpu().numpy().tolist())
    if i % 2000 == 0:
        print(f"  {i}/{len(texts_q)}")

scored_df = aligned_df.with_columns(
    pl.Series("pan_mb_score", all_probs, dtype=pl.Float32)
)
del mb_model, tokenizer
torch.cuda.empty_cache()
print(f"  Scoring done.")

# ── Stage 4: aggregation ──────────────────────────────────────────────────────
print("\n=== Stage 4: aggregation ===")

doc_results = {}
for row in s1_df.iter_rows(named=True):
    key = (int(row["plag_eid"]), int(row["src_eid"]))
    doc_results[key] = {
        "label":  int(row["label"]),
        "s1":     float(row["containment"]),
        "scores": [],
    }

for row in scored_df.iter_rows(named=True):
    key = (int(row["plag_eid"]), int(row["src_eid"]))
    if key in doc_results:
        doc_results[key]["scores"].append(float(row["pan_mb_score"]))

labels = np.array([v["label"] for v in doc_results.values()])
s1_vec = np.array([v["s1"]    for v in doc_results.values()])

N_BOOT = 2000
RNG    = np.random.RandomState(42)

def bootstrap_prauc_ci(y_true, y_score, n_boot=N_BOOT):
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = RNG.randint(0, n, n)
        yt, ys = y_true[idx], y_score[idx]
        if 0 < yt.sum() < len(yt):
            aucs.append(average_precision_score(yt, ys))
    aucs = np.array(aucs)
    return (round(float(np.percentile(aucs, 2.5)), 4),
            round(float(np.percentile(aucs, 97.5)), 4))

def bootstrap_delta_ci(y_true, score_a, score_b, n_boot=N_BOOT):
    deltas = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = RNG.randint(0, n, n)
        yt = y_true[idx]
        if 0 < yt.sum() < len(yt):
            deltas.append(average_precision_score(yt, score_b[idx]) -
                          average_precision_score(yt, score_a[idx]))
    deltas = np.array(deltas)
    return (round(float(np.percentile(deltas, 2.5)), 4),
            round(float(np.percentile(deltas, 97.5)), 4),
            round(float(np.mean(deltas > 0)), 4))

def precision_at_k(y_true, y_score, k):
    return round(float(y_true[np.argsort(y_score)[::-1][:k]].sum() / k), 4)

def expected_calibration_error(y_true, y_score, n_bins=5):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_score >= lo) & (y_score <= hi if i == n_bins - 1 else y_score < hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(float(y_score[mask].mean()) -
                                       float(y_true[mask].astype(float).mean()))
    return round(float(ece), 4)

strategies = {
    "max":   lambda s: agg_max(s)       if s else 0.0,
    "mean":  lambda s: agg_mean(s)      if s else 0.0,
    "top3":  lambda s: agg_topk(s, 3)   if s else 0.0,
    "top5":  lambda s: agg_topk(s, 5)   if s else 0.0,
    "top10": lambda s: agg_topk(s, 10)  if s else 0.0,
    "attn":  lambda s: agg_attention(s) if s else 0.0,
}

strat_results = {}
for name, fn in strategies.items():
    s4_vec  = np.array([fn(v["scores"]) for v in doc_results.values()])
    pr_s4   = float(average_precision_score(labels, s4_vec))
    ci_s4   = bootstrap_prauc_ci(labels, s4_vec)
    best_f1 = max(
        f1_score(labels, (s4_vec >= t).astype(int), average="macro", zero_division=0)
        for t in np.linspace(0.05, 0.95, 19)
    )
    brier_s4 = float(np.mean((s4_vec - labels.astype(float)) ** 2))
    fusion = {}
    for alpha in ALPHAS:
        fused   = alpha * s4_vec + (1 - alpha) * s1_vec
        pr_fus  = float(average_precision_score(labels, fused))
        ci_fus  = bootstrap_prauc_ci(labels, fused)
        _, _, p_pos = bootstrap_delta_ci(labels, s4_vec, fused)
        f1_fus  = max(
            f1_score(labels, (fused >= t).astype(int), average="macro", zero_division=0)
            for t in np.linspace(0.05, 0.95, 19)
        )
        fusion[f"alpha_{alpha}"] = {
            "pr_auc":        round(pr_fus, 4),
            "ci95":          list(ci_fus),
            "best_f1":       round(f1_fus, 4),
            "brier":         round(float(np.mean((fused - labels.astype(float))**2)), 4),
            "p_at_k":        {"p@5":  precision_at_k(labels, fused,  5),
                              "p@10": precision_at_k(labels, fused, 10),
                              "p@20": precision_at_k(labels, fused, 20)},
            "p_improvement": p_pos,
        }
    strat_results[name] = {
        "pr_auc":  round(pr_s4, 4),
        "ci95":    list(ci_s4),
        "best_f1": round(best_f1, 4),
        "brier":   round(brier_s4, 4),
        "ece":     expected_calibration_error(labels, s4_vec),
        "p_at_k":  {"p@5":  precision_at_k(labels, s4_vec,  5),
                    "p@10": precision_at_k(labels, s4_vec, 10),
                    "p@20": precision_at_k(labels, s4_vec, 20)},
        "fusion":  fusion,
    }
    print(f"  {name:<6}  PR-AUC={pr_s4:.4f}  F1={best_f1:.4f}  "
          f"fused@0.3={fusion['alpha_0.3']['pr_auc']:.4f}")

pr_s1    = float(average_precision_score(labels, s1_vec))
ci_s1    = bootstrap_prauc_ci(labels, s1_vec)
f1_s1    = max(f1_score(labels, (s1_vec >= t).astype(int), average="macro", zero_division=0)
               for t in np.linspace(0.05, 0.95, 19))
brier_s1 = float(np.mean((s1_vec - labels.astype(float))**2))
print(f"\n  Stage 1 alone: PR-AUC={pr_s1:.4f}  F1={f1_s1:.4f}  Brier={brier_s1:.4f}")

# ── Save output ───────────────────────────────────────────────────────────────
out = {
    "model_key":        "modernbert-pan-best",
    "model":            PAN_CKPT,
    "note":             "PAN-trained ModernBERT on PaperMill (Stage 2 alignments reused)",
    "n_total":          int(len(labels)),
    "n_pos":            int(labels.sum()),
    "n_neg":            int((labels == 0).sum()),
    "n_pairs_with_text": int(sum(1 for v in doc_results.values() if v["scores"])),
    "top_k":            5,
    "stage1_pr_auc":    round(pr_s1, 4),
    "stage1_best_f1":   round(f1_s1, 4),
    "stage1_brier":     round(brier_s1, 4),
    "stage1_ci95":      list(ci_s1),
    "stage4":           strat_results,
}

with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved → {OUT_JSON}")
print("\nDownload with:")
print(f"  databricks fs cp {OUT_JSON} data/results/papermill/papermill_pan_stage4_full_eval.json")
