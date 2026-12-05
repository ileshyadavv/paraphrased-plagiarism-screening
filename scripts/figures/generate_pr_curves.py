"""
Generate Stage 3 PR curve figure for thesis.

Runs inference on the local test set using the local ModernBERT-best checkpoint
(MPS on Apple Silicon), then plots precision-recall curves with:
  - ModernBERT-base (real curve from inference, with 95% CI band)
  - Random baseline (horizontal dashed line at prevalence)
  - LLM zero-shot operating point (single marker)
  - LLM few-shot operating point (single marker)

Output: docs/figures/fig_stage3_pr_curve.pdf / .png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.utils import resample
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import polars as pl

REPO_ROOT   = os.path.join(os.path.dirname(__file__), "../..")
CKPT_DIR    = os.path.join(REPO_ROOT, "models/stage3/modernbert-best")
TEST_PATH   = os.path.join(REPO_ROOT, "data/results/stage3/test.parquet")
RESULTS_DIR = os.path.join(REPO_ROOT, "data/results/stage3")
OUT_DIR     = os.path.join(REPO_ROOT, "docs/figures")
os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE  = 64
MAX_LENGTH  = 512
N_BOOTSTRAP = 2000
SEED        = 42

PROBS_CACHE  = os.path.join(RESULTS_DIR, "modernbert_test_probs.npy")
LABELS_CACHE = os.path.join(RESULTS_DIR, "test_labels.npy")

if os.path.exists(PROBS_CACHE) and os.path.exists(LABELS_CACHE):
    print("Loading cached predictions (skipping inference)...")
    probs  = np.load(PROBS_CACHE)
    labels = np.load(LABELS_CACHE)
    print(f"  {len(labels):,} pairs  |  positives: {labels.sum():,} ({labels.mean()*100:.1f}%)")
    print(f"  PR-AUC: {average_precision_score(labels, probs):.4f}")
else:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Inference device: {device}")

    print("Loading ModernBERT...")
    tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        CKPT_DIR, attn_implementation="eager"
    ).eval().to(device)

    print("Loading test set...")
    df = pl.read_parquet(TEST_PATH)
    texts_a = df["query_text"].to_list()
    texts_b = df["source_text"].to_list()
    labels  = df["label"].to_numpy()
    n = len(texts_a)
    print(f"  {n:,} pairs  |  positives: {labels.sum():,} ({labels.mean()*100:.1f}%)")

    probs = []
    print("Running inference...")
    for i in range(0, n, BATCH_SIZE):
        enc = tokenizer(
            texts_a[i:i+BATCH_SIZE], texts_b[i:i+BATCH_SIZE],
            truncation=True, max_length=MAX_LENGTH,
            padding=True, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy()
        probs.extend(p.tolist())
        if (i // BATCH_SIZE) % 20 == 0:
            print(f"  {i+BATCH_SIZE}/{n}")

    probs = np.array(probs)
    np.save(PROBS_CACHE,  probs)
    np.save(LABELS_CACHE, labels)
    print(f"Saved -> {PROBS_CACHE}")
    print(f"PR-AUC: {average_precision_score(labels, probs):.4f}")

# ── Bootstrap CI ─────────────────────────────────────────────────────────────
print(f"Bootstrap CI ({N_BOOTSTRAP} resamples)...")
rng = np.random.default_rng(SEED)
precision_interp_list = []
recall_grid = np.linspace(0, 1, 200)
boot_auc = []

for _ in range(N_BOOTSTRAP):
    idx = rng.integers(0, len(labels), size=len(labels))
    l_b, p_b = labels[idx], probs[idx]
    if l_b.sum() == 0 or l_b.sum() == len(l_b):
        continue
    prec_b, rec_b, _ = precision_recall_curve(l_b, p_b)
    prec_b, rec_b = prec_b[::-1], rec_b[::-1]
    prec_interp = np.interp(recall_grid, rec_b, prec_b, left=1.0, right=0.0)
    precision_interp_list.append(prec_interp)
    boot_auc.append(average_precision_score(l_b, p_b))

prec_matrix = np.stack(precision_interp_list, axis=0)
prec_lo = np.percentile(prec_matrix, 2.5,  axis=0)
prec_hi = np.percentile(prec_matrix, 97.5, axis=0)

prec_main, rec_main, _ = precision_recall_curve(labels, probs)
pr_auc_main = average_precision_score(labels, probs)
ci_lo, ci_hi = np.percentile(boot_auc, [2.5, 97.5])
print(f"  PR-AUC: {pr_auc_main:.4f}  CI95: [{ci_lo:.4f}, {ci_hi:.4f}]")

# ── Load LLM baseline operating points ───────────────────────────────────────
n_true_pos = int(labels.sum())
n_test     = len(labels)
n_true_neg = n_test - n_true_pos

def estimate_pr(n_pos_pred, f1_pos, n_tp):
    tp_est = f1_pos * (n_pos_pred + n_tp) / 2
    tp_est = max(0.0, min(tp_est, min(n_pos_pred, n_tp)))
    return tp_est / n_pos_pred, tp_est / n_tp  # precision, recall

def load_llm(fname):
    with open(os.path.join(RESULTS_DIR, fname)) as f:
        return json.load(f)

haiku_zs  = load_llm("llm-fp-haiku-simple-zeroshot-results.json")
haiku_fs  = load_llm("llm-fp-haiku-simple-fewshot-results.json")
sonnet_zs = load_llm("llm-fp-sonnet-simple-zeroshot-results.json")
sonnet_fs = load_llm("llm-fp-sonnet-simple-fewshot-results.json")
gpt_zs    = load_llm("llm-gpt54-simple-results.json")
gpt_fs    = load_llm("llm-gpt54-fewshot-results.json")

def op(d):
    return estimate_pr(d["n_pos_predicted"], d["f1_positive"], n_true_pos)

haiku_zs_prec,  haiku_zs_rec  = op(haiku_zs)
haiku_fs_prec,  haiku_fs_rec  = op(haiku_fs)
sonnet_zs_prec, sonnet_zs_rec = op(sonnet_zs)
sonnet_fs_prec, sonnet_fs_rec = op(sonnet_fs)
gpt_zs_prec,    gpt_zs_rec    = op(gpt_zs)
gpt_fs_prec,    gpt_fs_rec    = op(gpt_fs)

# ── Palette ───────────────────────────────────────────────────────────────────
C_NAVY       = "#1B2A4A"   # ModernBERT curve
C_ORANGE     = "#E07B39"   # Haiku
C_BLUE       = "#4E88C7"   # Sonnet
C_TEAL       = "#2EAA7B"   # GPT-5.4
C_GRAY       = "#8A96A8"   # Random baseline
C_LGRAY      = "#D6DCE4"
PREVALENCE   = labels.mean()

matplotlib.rcParams.update({
    "font.family":         "sans-serif",
    "font.sans-serif":     ["Arial", "Helvetica Neue", "DejaVu Sans"],
    "font.size":           10,
    "axes.labelsize":      11,
    "xtick.labelsize":     9.5,
    "ytick.labelsize":     9.5,
    "axes.linewidth":      0.9,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "legend.fontsize":     8.5,
    "legend.framealpha":   0.95,
    "legend.edgecolor":    C_LGRAY,
    "legend.borderpad":    0.5,
    "figure.dpi":          300,
    "savefig.dpi":         300,
    "figure.facecolor":    "white",
    "axes.facecolor":      "white",
})

fig, ax = plt.subplots(figsize=(6.0, 5.0))

# CI band
ax.fill_between(
    recall_grid, prec_lo, prec_hi,
    color=C_NAVY, alpha=0.12, linewidth=0, label="_ci",
)

# Main PR curve
prec_m = prec_main[::-1]
rec_m  = rec_main[::-1]
ax.plot(
    rec_m, prec_m, color=C_NAVY, linewidth=2.0,
    label=f"ModernBERT-base (PR-AUC={pr_auc_main:.3f}, CI$_{{95}}$=[{ci_lo:.3f},{ci_hi:.3f}])",
)

# Random baseline
ax.axhline(
    PREVALENCE, linestyle="--", color=C_GRAY, linewidth=1.0,
    label=f"Random baseline (prevalence={PREVALENCE:.3f})",
)

# LLM operating points
ax.scatter(haiku_zs_rec, haiku_zs_prec, marker="X", s=65,
           color=C_ORANGE, zorder=6, linewidths=0.6, edgecolors="white",
           label=f"Haiku simple zero-shot   (F1={haiku_zs['f1_macro']:.3f})")
ax.scatter(haiku_fs_rec, haiku_fs_prec, marker="D", s=50,
           color=C_ORANGE, zorder=6, linewidths=0.6, edgecolors="white",
           label=f"Haiku simple few-shot    (F1={haiku_fs['f1_macro']:.3f})")

ax.scatter(sonnet_zs_rec, sonnet_zs_prec, marker="X", s=65,
           color=C_BLUE, zorder=6, linewidths=0.6, edgecolors="white",
           label=f"Sonnet simple zero-shot  (F1={sonnet_zs['f1_macro']:.3f})")
ax.scatter(sonnet_fs_rec, sonnet_fs_prec, marker="D", s=50,
           color=C_BLUE, zorder=6, linewidths=0.6, edgecolors="white",
           label=f"Sonnet simple few-shot   (F1={sonnet_fs['f1_macro']:.3f})")

ax.scatter(gpt_zs_rec, gpt_zs_prec, marker="X", s=65,
           color=C_TEAL, zorder=6, linewidths=0.6, edgecolors="white",
           label=f"GPT-5.4 zero-shot        (F1={gpt_zs['f1_macro']:.3f}, PR-AUC={gpt_zs['pr_auc']:.3f})")
ax.scatter(gpt_fs_rec, gpt_fs_prec, marker="D", s=50,
           color=C_TEAL, zorder=6, linewidths=0.6, edgecolors="white",
           label=f"GPT-5.4 few-shot         (F1={gpt_fs['f1_macro']:.3f}, PR-AUC={gpt_fs['pr_auc']:.3f})")

# Trajectory arrows: X marker (zero-shot) → D marker (few-shot) per LLM
# Visualises the direction of few-shot improvement — full curves unavailable
# (LLMs output binary labels only, no per-pair probabilities stored)
for zs_r, zs_p, fs_r, fs_p, col in [
    (haiku_zs_rec,  haiku_zs_prec,  haiku_fs_rec,  haiku_fs_prec,  C_ORANGE),
    (sonnet_zs_rec, sonnet_zs_prec, sonnet_fs_rec, sonnet_fs_prec, C_BLUE),
    (gpt_zs_rec,    gpt_zs_prec,    gpt_fs_rec,    gpt_fs_prec,    C_TEAL),
]:
    ax.annotate(
        "",
        xy=(fs_r, fs_p),
        xytext=(zs_r, zs_p),
        arrowprops=dict(
            arrowstyle="-|>",
            color=col,
            lw=1.3,
            alpha=0.55,
            mutation_scale=12,
            shrinkA=6,
            shrinkB=6,
        ),
        zorder=5,
    )

ax.set_xlabel("Recall", fontsize=11)
ax.set_ylabel("Precision", fontsize=11)
ax.set_xlim(-0.01, 1.01)
ax.set_ylim(-0.01, 1.05)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax.grid(True, linestyle="-", linewidth=0.5, color="#E8ECF0", alpha=0.9)
ax.set_axisbelow(True)
ax.legend(loc="lower left", borderpad=0.6, handlelength=1.6, labelspacing=0.38,
          fontsize=7.8, framealpha=0.95, ncol=1)

plt.tight_layout(pad=1.0)
plt.savefig(os.path.join(OUT_DIR, "fig_stage3_pr_curve.pdf"),
            bbox_inches="tight", dpi=300)
plt.savefig(os.path.join(OUT_DIR, "fig_stage3_pr_curve.png"),
            bbox_inches="tight", dpi=300)
print(f"\nSaved fig_stage3_pr_curve.pdf / .png  -> {OUT_DIR}")
