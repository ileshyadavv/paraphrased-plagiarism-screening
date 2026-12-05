"""
PAN 2025 in-domain eval: modernbert-pan-best on pan2025_val_pairs.parquet.
Completes the bottom-right cell of the 2×2 cross-dataset transfer matrix (RQ3.4).
Output mirrors cross_dataset_pan2025_modernbert-base.json format exactly.

Strata evaluation strategy (matches cross_dataset reference):
  Each obfuscation / LLM stratum = positives of that type + ALL 223,700 negatives.
  This gives a fair comparison: every stratum is evaluated against the same negative
  background, so PR-AUC and F1 are directly comparable across strata.

Threshold (0.19): from val_pan_internal stored in the Databricks training output.
  The PAN model was trained on pan2025_train_pairs.parquet; threshold was tuned on
  an internal val split held out during training (never used for model updates).
  pan2025_val_pairs.parquet is a fully held-out evaluation set.

Run from repo root:
    python scripts/evaluation/local/eval_pan_indomain.py
"""
import json, sys, time
import numpy as np
import polars as pl
import torch
from sklearn.metrics import f1_score, average_precision_score

# ── Paths ────────────────────────────────────────────────────────────────────
CKPT      = "models/stage3/modernbert-pan-best"
DATA_PATH = "data/results/stage3/pan2025_val_pairs.parquet"
OUT_PATH  = "data/results/stage3/cross_dataset_pan2025_modernbert-pan-best.json"

THRESHOLD = 0.19   # from val_pan_internal (PAN training internal val split)
BATCH     = 32
MAX_LEN   = 512
N_BOOT    = 2000
SEED      = 42

# ── Device ───────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
print(f"Device: {DEVICE}")

tokenizer = AutoTokenizer = None
model     = None

def load_model():
    global tokenizer, model
    from transformers import AutoTokenizer as AT, AutoModelForSequenceClassification as AM
    tokenizer = AT.from_pretrained(CKPT)
    model = AM.from_pretrained(CKPT, attn_implementation="eager").eval().to(DEVICE)

# ── Inference ────────────────────────────────────────────────────────────────
def predict(texts_a, texts_b, desc=""):
    probs = []
    n = len(texts_a)
    t0 = time.time()
    for i in range(0, n, BATCH):
        enc = tokenizer(
            texts_a[i:i+BATCH], texts_b[i:i+BATCH],
            truncation=True, max_length=MAX_LEN,
            padding=True, return_tensors="pt",
        ).to(DEVICE)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy()
        probs.extend(p.tolist())
        if (i // BATCH) % 1000 == 0 and i > 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            eta  = (n - i) / rate / 60
            print(f"  [{desc}] {i:,}/{n:,}  eta={eta:.0f}m", flush=True)
    return np.array(probs)


# ── Precision@k ──────────────────────────────────────────────────────────────
def precision_at_k(y_true, y_score, k):
    top_k = np.argsort(y_score)[::-1][:k]
    return round(float(y_true[top_k].sum() / k), 4)


# ── Bootstrap CI ─────────────────────────────────────────────────────────────
def bootstrap_ci(y_true, y_probs, threshold, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_boots, f1_boots = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        lb, pb = y_true[idx], y_probs[idx]
        if lb.sum() == 0 or lb.sum() == len(lb):
            continue
        pr_boots.append(average_precision_score(lb, pb))
        f1_boots.append(f1_score(lb, (pb >= threshold).astype(int),
                                 average="macro", zero_division=0))
    return (
        [round(float(np.percentile(f1_boots, 2.5)), 4),
         round(float(np.percentile(f1_boots, 97.5)), 4)],
        [round(float(np.percentile(pr_boots, 2.5)), 4),
         round(float(np.percentile(pr_boots, 97.5)), 4)],
    )


# ── Metrics ──────────────────────────────────────────────────────────────────
def metrics(y_true, y_probs, threshold, compute_ci=False):
    preds  = (y_probs >= threshold).astype(int)
    f1_mac = float(f1_score(y_true, preds, average="macro",  zero_division=0))
    f1_pos = float(f1_score(y_true, preds, average="binary", zero_division=0))
    pr_auc = float(average_precision_score(y_true, y_probs) if y_true.sum() > 0 else 0.0)
    brier  = float(np.mean((y_probs - y_true.astype(float)) ** 2))
    out = {
        "f1_macro":  round(f1_mac, 4),
        "f1_pos":    round(f1_pos, 4),
        "pr_auc":    round(pr_auc, 4),
        "brier":     round(brier, 4),
        "p_at_5":    precision_at_k(y_true, y_probs, 5),
        "p_at_10":   precision_at_k(y_true, y_probs, 10),
        "p_at_20":   precision_at_k(y_true, y_probs, 20),
        "threshold": threshold,
        "n_pairs":   int(len(y_true)),
        "n_pos":     int(y_true.sum()),
    }
    if compute_ci and y_true.sum() > 0:
        f1_ci, pr_ci = bootstrap_ci(y_true, y_probs, threshold)
        out["f1_ci95"]     = f1_ci
        out["pr_auc_ci95"] = pr_ci
    return out


# ── Load data ────────────────────────────────────────────────────────────────
print(f"Loading {DATA_PATH}...")
df = pl.read_parquet(DATA_PATH)
print(f"  {len(df):,} pairs  pos={df['label'].sum():,}  neg={len(df)-df['label'].sum():,}")

texts_a  = df["query_text"].to_list()
texts_b  = df["source_text"].to_list()
labels   = np.array(df["label"].to_list())
obs_col  = np.array(df["obfuscation"].to_list())
llm_col  = np.array(df["llm"].to_list())

# Negative indices reused across all strata
neg_idx  = np.where(labels == 0)[0]

# ── Load model and run inference ─────────────────────────────────────────────
load_model()
print(f"\nRunning inference on {len(texts_a):,} pairs (batch={BATCH}, device={DEVICE})...")
t0 = time.time()
probs = predict(texts_a, texts_b, desc="overall")
elapsed = (time.time() - t0) / 60
print(f"  Done in {elapsed:.0f}m")

# ── Overall ──────────────────────────────────────────────────────────────────
print("\nComputing overall metrics...")
overall = metrics(labels, probs, THRESHOLD, compute_ci=True)
print(f"  F1={overall['f1_macro']}  PR-AUC={overall['pr_auc']}  Brier={overall['brier']}")
print(f"  F1 CI95={overall['f1_ci95']}  PR-AUC CI95={overall['pr_auc_ci95']}")

# ── Threshold sweep diagnostic (reported but NOT used as primary threshold) ──
print("\nThreshold sweep (diagnostic only — primary threshold = 0.19 from training):")
best_diag_t, best_diag_f1 = 0.5, 0.0
for t in np.arange(0.05, 0.95, 0.05):
    f1 = float(f1_score(labels, (probs >= t).astype(int), average="macro", zero_division=0))
    if f1 > best_diag_f1:
        best_diag_f1, best_diag_t = f1, float(t)
print(f"  Optimal threshold on eval data: t={best_diag_t:.2f}  F1={best_diag_f1:.4f}")
print(f"  Primary threshold (0.19)       : t=0.19  F1={overall['f1_macro']:.4f}")

# ── By obfuscation ───────────────────────────────────────────────────────────
# Strata = positives of that obfuscation + ALL negatives (matches reference)
print("\nBy obfuscation (positives of type + all negatives):")
by_obs = {}
for obs_val in ["simple", "medium", "hard"]:
    pos_idx = np.where((labels == 1) & (obs_col == obs_val))[0]
    idx     = np.concatenate([pos_idx, neg_idx])
    m       = metrics(labels[idx], probs[idx], THRESHOLD, compute_ci=True)
    by_obs[obs_val] = m
    print(f"  {obs_val}: n={m['n_pairs']:,}  pos={m['n_pos']:,}  "
          f"F1={m['f1_macro']}  PR-AUC={m['pr_auc']}")

# ── By LLM ───────────────────────────────────────────────────────────────────
# Strata = positives from that LLM + ALL negatives (matches reference)
# 'none' is skipped — it contains only negatives (no positive signal to evaluate)
print("\nBy LLM (positives from LLM + all negatives):")
by_llm = {}
for llm_val in ["DeepSeek-R1", "Llama-3", "Mistral"]:
    pos_idx = np.where((labels == 1) & (llm_col == llm_val))[0]
    idx     = np.concatenate([pos_idx, neg_idx])
    m       = metrics(labels[idx], probs[idx], THRESHOLD, compute_ci=True)
    by_llm[llm_val] = m
    print(f"  {llm_val}: n={m['n_pairs']:,}  pos={m['n_pos']:,}  "
          f"F1={m['f1_macro']}  PR-AUC={m['pr_auc']}")

# ── Save ─────────────────────────────────────────────────────────────────────
result = {
    "dataset":   "PAN 2025 in-domain",
    "model_key": "modernbert-pan-best",
    "checkpoint": CKPT,
    "threshold":  THRESHOLD,
    "threshold_note": (
        "0.19 from val_pan_internal in Databricks training output "
        "(PAN internal val, held out during training, not pan2025_val_pairs.parquet). "
        f"Diagnostic sweep on eval data found optimal t={best_diag_t:.2f} (F1={best_diag_f1:.4f})."
    ),
    "note": (
        f"PAN-trained ModernBERT evaluated on PAN 2025 val set (in-domain). "
        f"Completes bottom-right cell of 2x2 RQ3.4 transfer matrix. "
        f"Strata = positives of that type + all {len(neg_idx):,} negatives "
        f"(mirrors cross_dataset reference evaluation)."
    ),
    "overall":        overall,
    "by_obfuscation": by_obs,
    "by_llm":         by_llm,
    "diagnostic": {
        "optimal_threshold_on_eval": round(best_diag_t, 2),
        "optimal_f1_on_eval":        round(best_diag_f1, 4),
        "reported_threshold":        THRESHOLD,
        "reported_f1":               overall["f1_macro"],
    },
}

with open(OUT_PATH, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved → {OUT_PATH}")
