"""
Universal Stage 3 evaluator — works for any checkpoint.
Reports overall F1, rank-1 F1, PR-AUC, Precision@k, and bootstrap 95% CIs.

Rank-1 subset: hardest negatives — mean cosine 0.947 vs positives 0.916.
Overall F1 reflects production distribution; rank-1 F1 isolates genuine difficulty.
Bootstrap CIs required by methodology (Efron & Tibshirani 1994): with small
evaluation sets, point estimates alone are not credible.
"""
import os, subprocess, sys

# Pre-parse --transformers-req before pip install so the right version is installed.
# ModernBERT needs >=4.49 (ModernBertUnpaddedRotaryEmbedding fix); all others use >=4.40.
# Keeping this model-specific avoids newer sentencepiece on DeBERTa which triggers a
# protobuf descriptor conflict on the cluster.
_t_req = "transformers>=4.40,<5.0"
for _i, _arg in enumerate(sys.argv):
    if _arg == "--transformers-req" and _i + 1 < len(sys.argv):
        _t_req = sys.argv[_i + 1]
        break
subprocess.check_call([sys.executable, "-m", "pip", "install",
    _t_req, "scikit-learn>=1.4", "polars>=1.0", "-q"])

import json, os, sys as _sys
_sys.path.insert(0, "/dbfs/FileStore/thesis/pipeline")  # for pipeline.evaluation
import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, average_precision_score

# Bootstrap CI and Precision@k from shared pipeline module
try:
    from pipeline.evaluation import bootstrap_ci, precision_at_k
except ImportError:
    # Fallback: inline implementations if pipeline module not on path
    import math
    def bootstrap_ci(values, statistic=np.mean, n_resamples=10_000, ci_level=0.95, seed=42):
        arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
        if len(arr) < 2: return (float("nan"), float("nan"))
        rng = np.random.default_rng(seed)
        boots = [statistic(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_resamples)]
        lo, hi = (1-ci_level)/2*100, (1+ci_level)/2*100
        return (float(np.percentile(boots, lo)), float(np.percentile(boots, hi)))
    def precision_at_k(y_true, y_score, k):
        pairs = sorted(zip(y_score, y_true), reverse=True)
        return sum(label for _, label in pairs[:k]) / k if k else 0.0

# ── Configure per run ────────────────────────────────────────────────────────
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt",       required=True, help="Path to checkpoint dir")
parser.add_argument("--tokenizer",  required=True, help="HuggingFace model name for tokenizer")
parser.add_argument("--model-key",  required=True, help="Short name, e.g. bert-base")
parser.add_argument("--max-length", type=int, default=512)
parser.add_argument("--batch",      type=int, default=8)
parser.add_argument("--attn-impl",       default=None,
                    help="attn_implementation for from_pretrained (e.g. eager for ModernBERT on T4)")
parser.add_argument("--transformers-req", default="transformers>=4.40,<5.0",
                    help="pip requirement for transformers (pre-parsed before argparse for pip install)")
args = parser.parse_args()

VAL_PATH  = "/dbfs/FileStore/thesis/data/stage3/val.parquet"
TEST_PATH = "/dbfs/FileStore/thesis/data/stage3/test.parquet"
OUT_DIR   = "/dbfs/FileStore/thesis/models/stage3"
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE} | Model: {args.model_key} | Checkpoint: {args.ckpt}")
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
load_kwargs = {"attn_implementation": args.attn_impl} if args.attn_impl else {}
model = AutoModelForSequenceClassification.from_pretrained(args.ckpt, **load_kwargs)
model.eval().to(DEVICE)


def predict(df):
    texts_a, texts_b = df["query_text"].to_list(), df["source_text"].to_list()
    probs = []
    for i in range(0, len(texts_a), args.batch):
        enc = tokenizer(
            texts_a[i:i+args.batch], texts_b[i:i+args.batch],
            truncation=True, max_length=args.max_length,
            padding=True, return_tensors="pt",
        ).to(DEVICE)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy()
        probs.extend(p.tolist())
    return np.array(probs)


def best_threshold(probs, labels):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        f1 = f1_score(labels, (probs >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 2), round(best_f1, 4)


def metrics(labels, probs, threshold, compute_ci=False):
    preds  = (probs >= threshold).astype(int)
    f1     = float(f1_score(labels, preds, average="macro",  zero_division=0))
    f1_pos = float(f1_score(labels, preds, average="binary", zero_division=0))
    pr_auc = float(average_precision_score(labels, probs) if labels.sum() > 0 else 0.0)
    p_at_5  = precision_at_k(labels.tolist(), probs.tolist(), k=5)
    p_at_10 = precision_at_k(labels.tolist(), probs.tolist(), k=10)
    p_at_20 = precision_at_k(labels.tolist(), probs.tolist(), k=20)
    # Brier score: mean squared error between predicted probs and binary labels.
    # Measures calibration quality — lower is better (0 = perfect).
    # Random baseline at 9.9% positive rate: p(1-p) ≈ 0.089.
    brier = float(np.mean((probs - labels.astype(float)) ** 2))
    out = {
        "f1_macro":  round(f1,     4),
        "f1_pos":    round(f1_pos, 4),
        "pr_auc":    round(pr_auc, 4),
        "brier":     round(brier,  4),
        "p_at_5":    round(p_at_5,  4),
        "p_at_10":   round(p_at_10, 4),
        "p_at_20":   round(p_at_20, 4),
        "n_pairs":   int(len(labels)),
        "n_pos":     int(labels.sum()),
    }
    if compute_ci:
        # Bootstrap 95% CIs on PR-AUC via per-pair score resampling (Efron & Tibshirani 1994)
        # Resample (prob, label) pairs jointly to preserve pairing
        rng = np.random.default_rng(42)
        pr_auc_boots, f1_boots = [], []
        for _ in range(2000):
            idx = rng.integers(0, len(labels), size=len(labels))
            lb, pb = labels[idx], probs[idx]
            if lb.sum() == 0 or lb.sum() == len(lb): continue
            pr_auc_boots.append(average_precision_score(lb, pb))
            pb_t = (pb >= threshold).astype(int)
            f1_boots.append(f1_score(lb, pb_t, average="macro", zero_division=0))
        if pr_auc_boots:
            out["pr_auc_ci95"] = [round(np.percentile(pr_auc_boots, 2.5), 4),
                                   round(np.percentile(pr_auc_boots, 97.5), 4)]
            out["f1_ci95"]     = [round(np.percentile(f1_boots, 2.5), 4),
                                   round(np.percentile(f1_boots, 97.5), 4)]
    return out


def per_llm_metrics(df, probs, labels, threshold, rank1_mask=None):
    out = {}
    for llm in sorted(df["llm_label"].unique().to_list()):
        base_mask = np.array(df["llm_label"].to_list()) == llm
        if rank1_mask is not None:
            base_mask = base_mask & rank1_mask
        idx = np.where(base_mask)[0]
        if not len(idx):
            continue
        out[llm] = metrics(labels[idx], probs[idx], threshold)
    return out


val_df      = pl.read_parquet(VAL_PATH)
test_df     = pl.read_parquet(TEST_PATH)
val_labels  = np.array(val_df["label"].to_list())
test_labels = np.array(test_df["label"].to_list())
test_rank1  = (np.array(test_df["rank"].to_list()) == 1)

print("Val inference...")
val_probs = predict(val_df)
thr, val_f1 = best_threshold(val_probs, val_labels)
val_m = {**metrics(val_labels, val_probs, thr), "threshold": thr}
print(f"Val  F1={val_m['f1_macro']}  PR-AUC={val_m['pr_auc']}  threshold={thr}")

print("\nTest inference...")
test_probs = predict(test_df)
r1_idx = np.where(test_rank1)[0]

test_overall = {**metrics(test_labels, test_probs, thr, compute_ci=True), "threshold": thr}
test_rank1m  = {**metrics(test_labels[r1_idx], test_probs[r1_idx], thr, compute_ci=True),
                "threshold": thr,
                "note": "rank-1 pairs only; negatives have higher cosine than positives"}

ci_str = lambda m: f" [CI95: {m['f1_ci95'][0]:.4f}–{m['f1_ci95'][1]:.4f}]" if "f1_ci95" in m else ""
print(f"Test overall F1={test_overall['f1_macro']}{ci_str(test_overall)}  PR-AUC={test_overall['pr_auc']}  Brier={test_overall['brier']}")
print(f"             P@5={test_overall['p_at_5']}  P@10={test_overall['p_at_10']}  P@20={test_overall['p_at_20']}")
print(f"Test rank-1  F1={test_rank1m['f1_macro']}{ci_str(test_rank1m)}  n={test_rank1m['n_pairs']}  pos={test_rank1m['n_pos']}")

print("\nPer-LLM (overall → rank-1):")
test_per_llm      = per_llm_metrics(test_df, test_probs, test_labels, thr)
test_per_llm_rank1 = per_llm_metrics(test_df, test_probs, test_labels, thr, rank1_mask=test_rank1)
for llm in sorted(test_per_llm):
    m  = test_per_llm[llm]
    m1 = test_per_llm_rank1.get(llm, {})
    print(f"  {llm:<25} {m['f1_macro']:.4f} → {m1.get('f1_macro', float('nan')):.4f}  n={m['n_pairs']}")

results = {
    "model_key":   args.model_key,
    "checkpoint":  args.ckpt,
    "val":         val_m,
    "test_overall": test_overall,
    "test_rank1":   test_rank1m,
    "test_per_llm": test_per_llm,
    "test_per_llm_rank1": test_per_llm_rank1,
}
out_path = f"{OUT_DIR}/{args.model_key}-results-v2.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nDone → {out_path}")

# Save per-pair probabilities and labels for any post-hoc paired model comparison
probs_path  = f"{OUT_DIR}/{args.model_key}-test-probs.npy"
labels_path = f"{OUT_DIR}/test-labels.npy"
np.save(probs_path,  test_probs)
np.save(labels_path, test_labels)
print(f"Per-pair probs → {probs_path}")
print(f"Test labels    → {labels_path}")
