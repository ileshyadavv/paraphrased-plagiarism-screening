"""
Stage 3 — Cross-Dataset Evaluation: PlagBench (Databricks GPU).

PlagBench: 1,080 pairs (540 pos, 540 neg) at 50% positive rate.
Structure:
  - Positives: 60 per (LLM x type) — 3 LLMs × 3 types × 60 = 540 pairs
  - Negatives: 180 per LLM (also LLM-generated, no plagiarism) = 540 pairs

Stratification:
  - By plagiarism_type (paraphrase/verbatim/summary):
      180 pos of that type + ALL 540 negatives (negatives not type-tagged)
  - By generation (Input.gpt3/gpt4/llama):
      180 LLM-specific positives + 180 LLM-matched negatives = 360 pairs
      (negatives ARE LLM-tagged; use same-LLM negatives for clean comparison)

Note: 50% positive rate vs 9.9% training rate — absolute F1 is not directly
comparable to Fake Papers results. Interpret directionally.

Uses ModernBERT-base threshold 0.17 without re-tuning.
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.49,<5.0", "scikit-learn>=1.4", "polars>=1.0", "-q"])

import argparse, json, os
import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, average_precision_score

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt",       default="/dbfs/FileStore/thesis/models/stage3/modernbert-best")
parser.add_argument("--model-key",  default="modernbert-base")
parser.add_argument("--threshold",  type=float, default=0.17)
parser.add_argument("--attn-impl",  default="eager")
args = parser.parse_args()

CKPT_DIR   = args.ckpt
THRESHOLD  = args.threshold
DATA_PATH  = "/dbfs/FileStore/thesis/data/stage3/plagbench_pairs.parquet"
OUT_PATH   = f"/dbfs/FileStore/thesis/models/stage3/cross_dataset_plagbench_{args.model_key}.json"
BATCH_SIZE = 8
MAX_LENGTH = 512
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Data not found: {DATA_PATH}")

print(f"Device: {DEVICE} | Checkpoint: {CKPT_DIR} | Threshold: {THRESHOLD} | Model: {args.model_key}")
tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
load_kwargs = {"attn_implementation": args.attn_impl} if args.attn_impl else {}
model     = AutoModelForSequenceClassification.from_pretrained(CKPT_DIR, **load_kwargs)
model.eval().to(DEVICE)
print("Model loaded.")


def precision_at_k(y_true, y_score, k):
    pairs = sorted(zip(y_score, y_true), reverse=True)
    return sum(label for _, label in pairs[:k]) / k if k else 0.0


def compute_metrics(labels, probs, threshold, n_boot=2000):
    if labels.sum() == 0 or labels.sum() == len(labels):
        return {"note": "single-class stratum — metrics undefined",
                "n_pairs": int(len(labels)), "n_pos": int(labels.sum())}
    preds  = (probs >= threshold).astype(int)
    f1     = float(f1_score(labels, preds, average="macro",  zero_division=0))
    f1_pos = float(f1_score(labels, preds, average="binary", zero_division=0))
    pr_auc = float(average_precision_score(labels, probs))
    brier  = float(np.mean((probs - labels.astype(float)) ** 2))
    p_at_5  = precision_at_k(labels.tolist(), probs.tolist(), k=5)
    p_at_10 = precision_at_k(labels.tolist(), probs.tolist(), k=10)
    p_at_20 = precision_at_k(labels.tolist(), probs.tolist(), k=20)
    rng = np.random.default_rng(42)
    f1_boots, pr_auc_boots = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        lb, pb = labels[idx], probs[idx]
        if lb.sum() == 0 or lb.sum() == len(lb): continue
        f1_boots.append(f1_score(lb, (pb >= threshold).astype(int), average="macro", zero_division=0))
        pr_auc_boots.append(float(average_precision_score(lb, pb)))
    f1_ci     = [round(float(np.percentile(f1_boots,     2.5)), 4),
                 round(float(np.percentile(f1_boots,     97.5)), 4)] if f1_boots else None
    pr_auc_ci = [round(float(np.percentile(pr_auc_boots, 2.5)), 4),
                 round(float(np.percentile(pr_auc_boots, 97.5)), 4)] if pr_auc_boots else None
    return {
        "f1_macro":    round(f1,      4),
        "f1_pos":      round(f1_pos,  4),
        "pr_auc":      round(pr_auc,  4),
        "brier":       round(brier,   4),
        "p_at_5":      round(p_at_5,  4),
        "p_at_10":     round(p_at_10, 4),
        "p_at_20":     round(p_at_20, 4),
        "f1_ci95":     f1_ci,
        "pr_auc_ci95": pr_auc_ci,
        "threshold":   threshold,
        "n_pairs":     int(len(labels)),
        "n_pos":       int(labels.sum()),
    }


def predict_all(df):
    texts_a, texts_b = df["query_text"].to_list(), df["source_text"].to_list()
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


# ── Load data ────────────────────────────────────────────────────────────────
df     = pl.read_parquet(DATA_PATH)
labels = df["label"].to_numpy()
print(f"Loaded {len(df):,} pairs  pos={labels.sum():,}  neg={(labels==0).sum():,}")
print(f"plagiarism_type: {sorted([v for v in df['plagiarism_type'].unique().to_list() if v is not None])}")
print(f"generation:      {sorted(df['generation'].unique().to_list())}")

# ── Score all pairs ──────────────────────────────────────────────────────────
print("Running inference (1,080 pairs — should complete in ~1 min)...")
probs = predict_all(df)
print("Inference complete.")

# ── Overall ──────────────────────────────────────────────────────────────────
print("\n=== PlagBench — Overall (50% positive rate) ===")
overall = compute_metrics(labels, probs, THRESHOLD)
print(f"F1={overall['f1_macro']:.4f}  PR-AUC={overall['pr_auc']:.4f}  Brier={overall['brier']:.4f}")
print(f"CI95 F1={overall['f1_ci95']}  CI95 PR-AUC={overall['pr_auc_ci95']}")
print("NOTE: 50% positive rate — not directly comparable to Fake Papers (9.9%)")

all_neg_idx = np.where(labels == 0)[0]

# ── By plagiarism_type ────────────────────────────────────────────────────────
# Positives: typed (paraphrase/verbatim/summary); negatives: plagiarism_type=None
# Each stratum: positives of that type + ALL 540 negatives
print("\n=== By plagiarism_type (those 180 pos + all 540 neg each) ===")
by_type = {}
for val in sorted([v for v in df["plagiarism_type"].unique().to_list() if v is not None]):
    pos_idx = np.where((df["plagiarism_type"] == val).fill_null(False).to_numpy() & (labels == 1))[0]
    if not len(pos_idx): continue
    idx = np.concatenate([pos_idx, all_neg_idx])
    m = compute_metrics(labels[idx], probs[idx], THRESHOLD)
    by_type[val] = m
    print(f"  {val:<12} F1={m['f1_macro']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
          f"Brier={m['brier']:.4f}  CI95={m['f1_ci95']}")

# ── By generation (LLM) ───────────────────────────────────────────────────────
# Negatives ARE LLM-tagged (180 per LLM) — use same-LLM negatives for clean eval.
# Each stratum: 180 LLM-specific pos + 180 LLM-matched neg = 360 pairs
print("\n=== By generation (180 LLM-matched pos + 180 LLM-matched neg = 360 pairs each) ===")
by_generation = {}
for val in sorted(df["generation"].unique().to_list()):
    if val is None: continue
    strat_mask = (df["generation"] == val).fill_null(False).to_numpy()
    n_pos_strat = int((strat_mask & (labels == 1)).sum())
    n_neg_strat = int((strat_mask & (labels == 0)).sum())
    if n_pos_strat == 0: continue
    idx = np.where(strat_mask)[0]  # all rows for this LLM (pos + matched neg)
    m = compute_metrics(labels[idx], probs[idx], THRESHOLD)
    by_generation[val] = m
    print(f"  {val:<15} F1={m['f1_macro']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
          f"n_pos={n_pos_strat}  n_neg={n_neg_strat}")

# ── Save ─────────────────────────────────────────────────────────────────────
result = {
    "dataset": "PlagBench",
    "pairs": len(df), "n_pos": int(labels.sum()), "n_neg": int((labels==0).sum()),
    "checkpoint": CKPT_DIR, "threshold": THRESHOLD,
    "note": (
        "1,080 pairs at 50% positive rate. Positives: 60 per (LLM x type). "
        "Negatives: 180 per LLM (LLM-generated, no plagiarism). "
        "Per-type strat: those 180 pos + all 540 neg. "
        "Per-generation strat: 180 same-LLM pos + 180 same-LLM neg (360 pairs)."
    ),
    "overall":        overall,
    "by_type":        by_type,
    "by_generation":  by_generation,
}
with open(OUT_PATH, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved -> {OUT_PATH}")
print("Done.")
