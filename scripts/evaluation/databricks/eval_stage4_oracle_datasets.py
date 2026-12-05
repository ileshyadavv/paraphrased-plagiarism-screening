"""
Stage 4 — Document-Level Aggregation Evaluation (Databricks GPU).

Evaluates four aggregation strategies on:
  (a) 9 PaperMill confirmed plagiarism document pairs (all positives)
      — zero leakage: PaperMill is fully independent of Fake Papers training corpus
  (b) ~447 Fake Papers test document pairs (all positive at document level;
      grouped by (eid, llm_label), excluding llm_label='human' negatives)
      — zero leakage: 100 test docs have zero EID overlap with 800 training docs
  (c) PAN 2025: 7,976 document pairs (5,538 pos + 2,438 neg)
      — proper two-class doc-level eval: group by (susp_doc_id, src_doc_id),
        doc label = 1 if any excerpt is positive, else 0

Aggregation strategies:
  - max pooling: R = max(s_ij)
  - mean pooling: R = mean(s_ij)
  - top-k mean: R = mean of k highest s_ij  (k in {3, 5, 10})
  - attention-MIL: R = sum(softmax(s) * s)  — self-attention, no training required

Late fusion with S_struct (Stage 1 containment):
  R_final = alpha * R + (1-alpha) * S_struct
  NOTE: alpha is reported for three values (0.3, 0.5, 0.7) but NOT tuned here.
  Optimal alpha requires document-level negative pairs; tuning on positive-only
  data is trivially maximised by alpha→1 (ignore S_struct). Defer tuning to
  when Stage 2 alignment of PaperMill negative pairs is available.

Outputs:
  /dbfs/FileStore/thesis/models/stage4/stage4_results.json

DBFS prerequisites (upload before submitting):
  - /dbfs/FileStore/thesis/data/stage4/papermill_aligned_pairs.parquet
      (copy of data/results/papermill/stage2_aligned_paragraphs.parquet)
  - /dbfs/FileStore/thesis/data/stage4/stage1_scores.parquet
      (copy of data/results/papermill/stage1_eval_all_pairs.parquet)
  Test pairs already at /dbfs/FileStore/thesis/data/stage3/test.parquet
  PAN 2025 pairs at /dbfs/FileStore/thesis/data/stage3/pan2025_val_pairs.parquet
    (must be regenerated with pan2025_build_pairs.py to include susp_doc_id/src_doc_id)
  ModernBERT checkpoint at /dbfs/FileStore/thesis/models/stage3/modernbert-best
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.49,<5.0", "scikit-learn>=1.4", "polars>=1.0", "-q"])

import json, os
import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import average_precision_score

CKPT_DIR      = "/dbfs/FileStore/thesis/models/stage3/modernbert-best"
# 9 positive pairs with paragraph text (from stage2 alignment)
PAPERMILL_PATH   = "/dbfs/FileStore/thesis/data/stage4/papermill_aligned_pairs.parquet"
# Complete PaperMill eval set: 124 pairs (14 pos + 110 neg), Stage 1 features only
S1_PATH       = "/dbfs/FileStore/thesis/data/stage4/stage1_scores.parquet"
TEST_PATH     = "/dbfs/FileStore/thesis/data/stage3/test.parquet"
# PAN 2025: must include susp_doc_id/src_doc_id (regenerate with pan2025_build_pairs.py)
PAN_PATH      = "/dbfs/FileStore/thesis/data/stage3/pan2025_val_pairs.parquet"
OUT_PATH      = "/dbfs/FileStore/thesis/models/stage4/stage4_results.json"
# Excerpt-level evidence outputs (s_ij per passage — for reproducibility + interpretability)
PAPERMILL_EXCERPT_OUT = "/dbfs/FileStore/thesis/models/stage4/papermill_excerpt_scores.parquet"
PAN_EXCERPT_OUT    = "/dbfs/FileStore/thesis/models/stage4/pan2025_excerpt_scores.parquet"
EVIDENCE_TEXT_LEN  = 300  # chars kept per excerpt in evidence artifacts
BATCH_SIZE    = 64
MAX_LENGTH    = 512
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("/dbfs/FileStore/thesis/models/stage4", exist_ok=True)
print(f"Device: {DEVICE}")

tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(
    CKPT_DIR, attn_implementation="eager")
model.eval().to(DEVICE)
print("Model loaded.")


def infer(texts_a, texts_b):
    probs = []
    for i in range(0, len(texts_a), BATCH_SIZE):
        enc = tokenizer(
            texts_a[i:i+BATCH_SIZE], texts_b[i:i+BATCH_SIZE],
            truncation=True, max_length=MAX_LENGTH,
            padding=True, return_tensors="pt",
        ).to(DEVICE)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy()
        probs.extend(p.tolist())
    return np.array(probs)


def agg_max(s):     return float(np.max(s))
def agg_mean(s):    return float(np.mean(s))
def agg_topk(s, k): return float(np.mean(np.sort(s)[::-1][:k]))

def agg_attention(s):
    s = np.array(s, dtype=float)
    w = np.exp(s - s.max())
    w /= w.sum()
    return float(np.dot(w, s))

def compute_doc_scores_papermill(df_pairs, probs):
    df_scored = df_pairs.with_columns(pl.Series("s_ij", probs.tolist()))
    rows = []
    for (eid_p, eid_s), grp in df_scored.group_by(["plag_eid", "src_eid"]):
        s = grp["s_ij"].to_numpy()
        top3_idx = [int(x) for x in np.argsort(s)[::-1][:3]]
        row = {
            "plag_eid":      int(eid_p),
            "src_eid":       int(eid_s),
            "n_pairs":       len(s),
            "n_true":        int(grp["is_pair"].sum()),
            "max":           agg_max(s),
            "mean":          agg_mean(s),
            "top3_mean":     agg_topk(s, 3),
            "top5_mean":     agg_topk(s, 5),
            "top10_mean":    agg_topk(s, min(10, len(s))),
            "attention":     agg_attention(s),
            "top3_evidence": [
                {
                    "s_ij":    round(float(s[i]), 4),
                    "plag":    grp["plag_text"][i][:EVIDENCE_TEXT_LEN],
                    "src":     grp["src_text"][i][:EVIDENCE_TEXT_LEN],
                    "is_pair": bool(grp["is_pair"][i]),
                }
                for i in top3_idx
            ],
        }
        rows.append(row)
    return rows


def compute_doc_scores_pan2025(df_pairs, probs):
    """Group by (susp_doc_id, src_doc_id) — doc label = 1 if any excerpt is positive."""
    df_scored = df_pairs.with_columns(pl.Series("s_ij", probs.tolist()))
    rows = []
    for (susp_id, src_id), grp in df_scored.group_by(["susp_doc_id", "src_doc_id"]):
        s = grp["s_ij"].to_numpy()
        top3_idx = [int(x) for x in np.argsort(s)[::-1][:3]]
        row = {
            "susp_doc_id":   str(susp_id),
            "src_doc_id":    str(src_id),
            "label":         int(grp["label"].max()),  # 1 if any excerpt is positive
            "n_pairs":       len(s),
            "max":           agg_max(s),
            "mean":          agg_mean(s),
            "top3_mean":     agg_topk(s, 3),
            "top5_mean":     agg_topk(s, 5),
            "top10_mean":    agg_topk(s, min(10, len(s))),
            "attention":     agg_attention(s),
            "top3_evidence": [
                {
                    "s_ij":        round(float(s[i]), 4),
                    "query":       grp["query_text"][i][:EVIDENCE_TEXT_LEN],
                    "source":      grp["source_text"][i][:EVIDENCE_TEXT_LEN],
                    "obfuscation": grp["obfuscation"][i],
                    "llm":         grp["llm"][i],
                }
                for i in top3_idx
            ],
        }
        rows.append(row)
    return rows


def compute_doc_scores_fakepaper(df_pairs, probs):
    """Group by (eid, llm_label) — each combo = one suspect document."""
    df_scored = df_pairs.with_columns(pl.Series("s_ij", probs.tolist()))
    # Exclude human negative pairs (0% positive rate, not real document pairs)
    df_llm = df_scored.filter(pl.col("llm_label") != "human")
    rows = []
    for (eid, llm), grp in df_llm.group_by(["eid", "llm_label"]):
        s = grp["s_ij"].to_numpy()
        row = {
            "eid":        int(eid),
            "llm_label":  str(llm),
            "n_pairs":    len(s),
            "n_pos_para": int(grp["label"].sum()),
            "max":        agg_max(s),
            "mean":       agg_mean(s),
            "top3_mean":  agg_topk(s, 3),
            "top5_mean":  agg_topk(s, 5),
            "top10_mean": agg_topk(s, min(10, len(s))),
            "attention":  agg_attention(s),
        }
        rows.append(row)
    return rows


def brier_set(scores, labels):
    s = np.array(scores)
    l = np.array(labels, dtype=float)
    return float(np.mean((s - l) ** 2))

def calibration_summary(doc_rows, labels, strat_name):
    strategies = ["max", "mean", "top3_mean", "top5_mean", "top10_mean", "attention"]
    result = {}
    for strat in strategies:
        scores = [r[strat] for r in doc_rows]
        brier  = brier_set(scores, labels)
        result[strat] = {
            "mean_score":  round(float(np.mean(scores)), 4),
            "min_score":   round(float(np.min(scores)), 4),
            "max_score":   round(float(np.max(scores)), 4),
            "brier":       round(brier, 4),
            "n":           len(scores),
        }
        print(f"  {strat_name} | {strat:<12}  "
              f"mean={result[strat]['mean_score']:.4f}  "
              f"min={result[strat]['min_score']:.4f}  "
              f"brier={brier:.4f}")
    return result


# ── (a) PaperMill evaluation ────────────────────────────────────────────────────
print("\n=== PaperMill: 9 confirmed plagiarism doc pairs ===")
papermill = pl.read_parquet(PAPERMILL_PATH)
print(f"Loaded {len(papermill):,} aligned pairs across "
      f"{papermill.select(['plag_eid','src_eid']).unique().shape[0]} doc pairs")

papermill_probs = infer(papermill["plag_text"].to_list(), papermill["src_text"].to_list())

# Save excerpt-level evidence (s_ij per passage) for reproducibility
papermill.with_columns(pl.Series("s_ij", papermill_probs.tolist())).write_parquet(PAPERMILL_EXCERPT_OUT)
print(f"PaperMill excerpt scores saved -> {PAPERMILL_EXCERPT_OUT}")

papermill_rows  = compute_doc_scores_papermill(papermill, papermill_probs)
papermill_labels = [1] * len(papermill_rows)  # all 9 are confirmed positives

print(f"Aggregation results (all positives, Brier = (R-1)^2):")
papermill_metrics = calibration_summary(papermill_rows, papermill_labels, "PaperMill")

# Add Stage 1 containment score for late fusion
try:
    s1_df = pl.read_parquet(S1_PATH).filter(pl.col("label") == 1)
    s1_map = {
        (int(r["plag_eid"]), int(r["src_eid"])): float(r["containment"])
        for r in s1_df.iter_rows(named=True)
    }
    for r in papermill_rows:
        key = (r["plag_eid"], r["src_eid"])
        r["s_struct"] = s1_map.get(key, float("nan"))

    fused = {}
    for alpha in [0.3, 0.5, 0.7]:  # reported range only; not tuned (requires negatives)
        scores = [
            alpha * r["attention"] + (1 - alpha) * r.get("s_struct", 0.0)
            for r in papermill_rows
        ]
        fused[f"alpha_{alpha}"] = {
            "mean_score": round(float(np.mean([s for s in scores if not np.isnan(s)])), 4),
            "brier":      round(brier_set(
                [s for s in scores if not np.isnan(s)],
                [1] * sum(1 for s in scores if not np.isnan(s))), 4),
        }
    print(f"\nLate fusion (attention-MIL + S_struct):")
    for k, v in fused.items():
        print(f"  {k}: mean={v['mean_score']:.4f}  brier={v['brier']:.4f}")
except Exception as e:
    print(f"Stage 1 scores not available for late fusion: {e}")
    fused = {}

# ── Full 124-pair PaperMill evaluation (positives + negatives) ─────────────────
try:
    from sklearn.metrics import average_precision_score, f1_score as skf1
    s1_full = pl.read_parquet(S1_PATH)
    s1_full_map = {
        (int(r["plag_eid"]), int(r["src_eid"])): {
            "label": int(r["label"]),
            "containment": float(r["containment"]),
        }
        for r in s1_full.iter_rows(named=True)
    }
    all_labels, all_s4_max, all_s1 = [], [], []
    for key, meta in s1_full_map.items():
        matched = next((r for r in papermill_rows if r["plag_eid"] == key[0] and r["src_eid"] == key[1]), None)
        s4_max = matched["max"] if matched else 0.0
        all_labels.append(meta["label"])
        all_s4_max.append(s4_max)
        all_s1.append(meta["containment"])
    all_labels = np.array(all_labels)
    all_s4_max = np.array(all_s4_max)
    all_s1     = np.array(all_s1)
    pr_s1   = float(average_precision_score(all_labels, all_s1))
    pr_s4   = float(average_precision_score(all_labels, all_s4_max))
    pr_fuse = float(average_precision_score(all_labels, 0.5*all_s4_max + 0.5*all_s1))
    print(f"\n=== Full 124-pair PaperMill eval (14 pos + 110 neg) ===")
    print(f"  Stage 1 containment:  PR-AUC={pr_s1:.4f}")
    print(f"  Stage 4 max pooling:  PR-AUC={pr_s4:.4f}")
    print(f"  Fusion (alpha=0.5):   PR-AUC={pr_fuse:.4f}")
    print(f"  NOTE: negatives assigned R=0 (no Stage 2 alignment run yet)")
    full_eval = {"pr_s1": pr_s1, "pr_s4": pr_s4, "pr_fusion_0.5": pr_fuse,
                 "n_total": int(len(all_labels)), "n_pos": int(all_labels.sum()),
                 "note": "110 negatives assigned R=0 (conservative proxy)"}
except Exception as e:
    print(f"Full 124-pair eval failed: {e}")
    full_eval = {}


# ── (b) Fake Papers test set (document level) ────────────────────────────────
print("\n=== Fake Papers test set: 100 documents (all positive at doc level) ===")
test_df   = pl.read_parquet(TEST_PATH)
print(f"Loaded {len(test_df):,} pairs, {test_df['eid'].n_unique()} unique docs")

test_probs = infer(test_df["query_text"].to_list(), test_df["source_text"].to_list())
test_rows  = compute_doc_scores_fakepaper(test_df, test_probs)
# All (eid, llm_label) document pairs are confirmed paraphrases = positive
test_labels = [1] * len(test_rows)
print(f"\nAggregation results ({len(test_rows)} docs, all positives):")
test_metrics = calibration_summary(test_rows, test_labels, "Fake-Papers")

# Fraction of docs with R > 0.5 (detection rate at threshold=0.5)
for strat in ["max", "mean", "top5_mean", "attention"]:
    scores     = [r[strat] for r in test_rows]
    recall_50  = float(np.mean(np.array(scores) > 0.5))
    recall_17  = float(np.mean(np.array(scores) > 0.17))
    print(f"  {strat:<12}  recall@0.5={recall_50:.3f}  recall@0.17={recall_17:.3f}")


# ── (c) PAN 2025 document-level evaluation ───────────────────────────────────
print("\n=== PAN 2025: 7,976 document pairs (5,538 pos + 2,438 neg) ===")
pan_eval = {}
try:
    pan_df = pl.read_parquet(PAN_PATH)
    if "susp_doc_id" not in pan_df.columns or "src_doc_id" not in pan_df.columns:
        raise ValueError(
            "pan2025_val_pairs.parquet missing susp_doc_id/src_doc_id columns — "
            "regenerate with scripts/data/pan2025_build_pairs.py"
        )
    n_doc_pairs = pan_df.select(["susp_doc_id", "src_doc_id"]).unique().shape[0]
    print(f"Loaded {len(pan_df):,} excerpt pairs across {n_doc_pairs:,} document pairs")

    pan_probs = infer(pan_df["query_text"].to_list(), pan_df["source_text"].to_list())

    # Save excerpt-level evidence parquet (all 447K rows with s_ij, truncated text)
    pan_evidence = pan_df.with_columns([
        pl.Series("s_ij", pan_probs.tolist()),
        pl.col("query_text").str.slice(0, EVIDENCE_TEXT_LEN).alias("query_text"),
        pl.col("source_text").str.slice(0, EVIDENCE_TEXT_LEN).alias("source_text"),
    ])
    pan_evidence.write_parquet(PAN_EXCERPT_OUT)
    print(f"PAN 2025 excerpt scores saved -> {PAN_EXCERPT_OUT}")

    pan_rows  = compute_doc_scores_pan2025(pan_df, pan_probs)
    pan_labels = np.array([r["label"] for r in pan_rows])
    print(f"Document pairs: {len(pan_rows):,}  pos={int(pan_labels.sum()):,}  neg={int((pan_labels==0).sum()):,}")

    pan_eval_strats = {}
    strats = ["max", "mean", "top3_mean", "top5_mean", "top10_mean", "attention"]
    print("\nPR-AUC and Brier per aggregation strategy:")
    for strat in strats:
        scores   = np.array([r[strat] for r in pan_rows])
        pr_auc   = float(average_precision_score(pan_labels, scores))
        brier    = brier_set(scores.tolist(), pan_labels.tolist())
        pan_eval_strats[strat] = {"pr_auc": round(pr_auc, 4), "brier": round(brier, 4)}
        print(f"  {strat:<12}  PR-AUC={pr_auc:.4f}  Brier={brier:.4f}")

    pan_eval = {
        "n_doc_pairs":   len(pan_rows),
        "n_pos":         int(pan_labels.sum()),
        "n_neg":         int((pan_labels == 0).sum()),
        "strategies":    pan_eval_strats,
        "doc_scores":    pan_rows,   # 7,976 entries, each with top3_evidence
        "excerpt_scores_path": PAN_EXCERPT_OUT,
        "note": (
            "Two-class document-level eval: 5,538 positive doc pairs (arXiv paraphrases by "
            "DeepSeek-R1/Llama-3/Mistral) + 2,438 negative doc pairs (zero-plagiarism PAN pairs). "
            "doc_label = max(excerpt_label) per (susp_doc_id, src_doc_id) group. "
            "top3_evidence in each doc_scores entry = top-3 passages by s_ij with truncated text. "
            "Full excerpt scores (all 447K rows) in pan2025_excerpt_scores.parquet."
        ),
    }
except Exception as e:
    print(f"PAN 2025 doc-level eval failed: {e}")
    pan_eval = {"error": str(e)}

# ── Save ─────────────────────────────────────────────────────────────────────
result = {
    "papermill": {
        "n_doc_pairs":        len(papermill_rows),
        "all_positives":      True,
        "per_strategy":       papermill_metrics,
        "late_fusion":        fused,
        "doc_scores":         papermill_rows,   # 9 entries, each with top3_evidence
        "excerpt_scores_path": PAPERMILL_EXCERPT_OUT,
    },
    "fake_papers_test": {
        "n_docs":         len(test_rows),
        "all_positives":  True,
        "per_strategy":   test_metrics,
        "note": (
            "All 100 test docs are confirmed paraphrases. "
            "Brier = (R-1)^2 measures how close to 1.0 each strategy scores confirmed positives. "
            "Document-level negative pairs require an additional Stage-2 alignment pass."
        ),
    },
    "pan2025_doc_level": pan_eval,
    "note": (
        "Self-attention MIL: a_j = softmax(s)_j, R = sum(a_j * s_j). "
        "No training required — attention weights derived from ModernBERT excerpt scores. "
        "Late fusion: R_final = alpha * R_attention + (1-alpha) * S_struct."
    ),
}
with open(OUT_PATH, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved -> {OUT_PATH}")
print("Done.")
