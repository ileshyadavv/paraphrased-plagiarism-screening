"""
Stage 3 — Cross-Dataset Evaluation: PAN 2025 (Databricks GPU).

PAN 2025 validation set: 447,400 pairs
  - 223,700 positives (XML char-offset spans; LLMs: DeepSeek-R1, Llama-3, Mistral)
  - 223,700 negatives (from 2,438 zero-plagiarism document pairs)

Negatives are generic (obfuscation="none", llm="none") — not tied to any LLM
or difficulty level. Stratified evaluation correctly mixes each positive stratum
with ALL 223,700 negatives so F1/PR-AUC reflect genuine detection difficulty.

Run with default ModernBERT, or pass --ckpt and --model-key for other models:
  default:  python eval_pan2025.py
  deberta:  python eval_pan2025.py --ckpt /dbfs/.../deberta-best --model-key deberta-v3-base --threshold 0.25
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
DATA_PATH  = "/dbfs/FileStore/thesis/data/stage3/pan2025_pairs.parquet"
# model_key suffix distinguishes ModernBERT from DeBERTa runs in the same output dir
OUT_PATH   = f"/dbfs/FileStore/thesis/models/stage3/cross_dataset_pan2025_{args.model_key}.json"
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


def compute_metrics(labels, probs, threshold, n_boot=None):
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
    n_boot  = n_boot or (500 if len(labels) > 50_000 else 2000)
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
        if (i // BATCH_SIZE) % 500 == 0:
            print(f"  {i:,}/{len(texts_a):,} pairs scored...")
    return np.array(probs)


# ── Load data ────────────────────────────────────────────────────────────────
df     = pl.read_parquet(DATA_PATH)
labels = df["label"].to_numpy()
print(f"Loaded {len(df):,} pairs  pos={labels.sum():,}  neg={(labels==0).sum():,}")

# ── Score all pairs ──────────────────────────────────────────────────────────
print("Running inference...")
probs = predict_all(df)
print("Inference complete.")

# ── Overall ──────────────────────────────────────────────────────────────────
print("\n=== PAN 2025 — Overall ===")
overall = compute_metrics(labels, probs, THRESHOLD)
print(f"F1={overall['f1_macro']:.4f}  PR-AUC={overall['pr_auc']:.4f}  Brier={overall['brier']:.4f}")
print(f"CI95 F1={overall['f1_ci95']}  CI95 PR-AUC={overall['pr_auc_ci95']}")

all_neg_idx = np.where(labels == 0)[0]

# ── By obfuscation difficulty ────────────────────────────────────────────────
# Each stratum: positives of that difficulty + ALL 223,700 negatives
print("\n=== By obfuscation (positives of that level vs all negatives) ===")
by_obfuscation = {}
for val in sorted(df["obfuscation"].unique().to_list()):
    if val is None or val.lower() == "none": continue
    pos_idx = np.where((df["obfuscation"] == val).to_numpy() & (labels == 1))[0]
    if not len(pos_idx): continue
    idx = np.concatenate([pos_idx, all_neg_idx])
    m = compute_metrics(labels[idx], probs[idx], THRESHOLD, n_boot=500)
    by_obfuscation[val] = m
    print(f"  {val:<8} F1={m['f1_macro']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
          f"Brier={m['brier']:.4f}  n_pos={len(pos_idx)}")

# ── By LLM ──────────────────────────────────────────────────────────────────
# Each stratum: positives from that LLM + ALL 223,700 negatives
print("\n=== By LLM (positives from that LLM vs all negatives) ===")
by_llm = {}
for val in sorted(df["llm"].unique().to_list()):
    if val is None or val.lower() == "none": continue
    pos_idx = np.where((df["llm"] == val).to_numpy() & (labels == 1))[0]
    if not len(pos_idx): continue
    idx = np.concatenate([pos_idx, all_neg_idx])
    m = compute_metrics(labels[idx], probs[idx], THRESHOLD, n_boot=500)
    by_llm[val] = m
    print(f"  {val:<15} F1={m['f1_macro']:.4f}  PR-AUC={m['pr_auc']:.4f}  n_pos={len(pos_idx)}")

# ── Save ─────────────────────────────────────────────────────────────────────
result = {
    "dataset": "PAN 2025 validation",
    "pairs": len(df), "n_pos": int(labels.sum()), "n_neg": int((labels==0).sum()),
    "checkpoint": CKPT_DIR, "threshold": THRESHOLD,
    "note": (
        "447,400 pairs: 223,700 positives (DeepSeek-R1/Llama-3/Mistral paraphrases) + "
        "223,700 negatives (authentic zero-plagiarism document pairs). "
        "Stratified evaluation: each stratum = those positives + all 223,700 negatives."
    ),
    "overall":        overall,
    "by_obfuscation": by_obfuscation,
    "by_llm":         by_llm,
}
with open(OUT_PATH, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved -> {OUT_PATH}")
print("Done.")
