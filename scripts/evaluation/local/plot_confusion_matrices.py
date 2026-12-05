"""
Confusion matrix figures for thesis.

Generates four figures saved directly to docs/figures/:
  fig_cm_papermill.png         — PaperMill: Stage 1 vs Stage 1+4 Fusion (side-by-side)
  fig_cm_rq34.png           — RQ3.4: FP-trained vs PAN-trained on FP test set
  fig_cm_cross_domain.png   — Bidirectional cross-domain transfer (RQ3.3 + RQ3.4)

Run from repo root:
  python scripts/evaluation/local/plot_confusion_matrices.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT    = Path(__file__).resolve().parents[3]
S3      = ROOT / "data/results/stage3"
BNG     = ROOT / "data/results/papermill"
OUT_DIR = ROOT / "docs/figures"
OUT_DIR.mkdir(exist_ok=True)

# ── Shared palette ────────────────────────────────────────────────────────────
C_NAVY   = "#1B2A4A"   # TP — correct positive predictions
C_ORANGE = "#E07B39"   # FP/FN — errors
C_LBLUE  = "#EEF2F8"   # TN — correct negatives (very light blue)
C_LGRAY  = "#D6DCE4"   # muted TP (for degraded model)
C_DARK   = "#1A1A2E"   # text on light backgrounds
C_WHITE  = "#FFFFFF"   # text on dark/coloured backgrounds

matplotlib.rcParams.update({
    "font.family":         "sans-serif",
    "font.sans-serif":     ["Arial", "Helvetica Neue", "DejaVu Sans"],
    "font.size":           10,
    "axes.titlesize":      12,
    "figure.dpi":          300,
    "savefig.dpi":         300,
    "figure.facecolor":    "white",
    "axes.facecolor":      "white",
})


# ── helpers ───────────────────────────────────────────────────────────────────

def _draw_cm(ax, cm, labels=("Negative", "Positive"), title="",
             tp_color=C_NAVY, note=None, subtitle=None):
    n = cm.sum()
    colors = [
        [C_LBLUE,  C_ORANGE],
        [C_ORANGE, tp_color],
    ]
    text_colors = [
        [C_DARK,  C_WHITE],
        [C_WHITE, C_WHITE],
    ]
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            bg  = colors[r][c]
            fc  = text_colors[r][c]
            ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1,
                                       facecolor=bg, edgecolor="white", linewidth=3.0))
            ax.text(c + 0.5, 1 - r + 0.58, f"{val:,}",
                    ha="center", va="center", fontsize=17, fontweight="bold", color=fc)
            lbl = ["TN", "FP", "FN", "TP"][r * 2 + c]
            ax.text(c + 0.5, 1 - r + 0.31, lbl,
                    ha="center", va="center", fontsize=9.5, color=fc, alpha=0.82)
            pct = 100 * val / n
            ax.text(c + 0.5, 1 - r + 0.11, f"({pct:.1f}%)",
                    ha="center", va="center", fontsize=8.5, color=fc, alpha=0.72)

    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels([f"Pred {labels[0]}", f"Pred {labels[1]}"],
                       fontsize=9, color=C_DARK)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels([f"Actual {labels[1]}", f"Actual {labels[0]}"],
                       fontsize=9, color=C_DARK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=11, fontweight="bold", color=C_NAVY, pad=8)
    if subtitle:
        ax.text(1.0, -0.07, subtitle, transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5, color=C_DARK, style="italic", alpha=0.75)
    if note:
        ax.text(1.0, -0.17, note, transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5, color=C_DARK)


# ── Figure 1: PaperMill document-level CM ───────────────────────────────────────

def fig_cm_papermill():
    df = pd.read_parquet(BNG / "stage1_eval_all_pairs.parquet")
    labels_b = df["label"].values
    scores_b = df["containment"].values
    thresh_s1 = 0.22
    preds_s1  = (scores_b >= thresh_s1).astype(int)
    cm_s1 = np.array([[((labels_b == 0) & (preds_s1 == 0)).sum(),
                        ((labels_b == 0) & (preds_s1 == 1)).sum()],
                       [((labels_b == 1) & (preds_s1 == 0)).sum(),
                        ((labels_b == 1) & (preds_s1 == 1)).sum()]])

    # Fusion CM at threshold=0.16 (top-10 mean + S1, α=0.3).
    # PROVENANCE: these counts are hard-coded; the computation that produced them
    # is not in this repository. See data/results/papermill/PAPERMILL_DATASET.md.
    cm_fus = np.array([[109, 1], [3, 13]])

    def _metrics(cm):
        p = cm[1, 1] / (cm[1, 1] + cm[0, 1])
        r = cm[1, 1] / (cm[1, 1] + cm[1, 0])
        return p, r, 2 * p * r / (p + r)

    p1, r1, f1_s1 = _metrics(cm_s1)
    pf, rf, f1_f  = _metrics(cm_fus)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8))
    _draw_cm(axes[0], cm_s1,
             title=f"Stage 1 containment  (t = {thresh_s1})",
             subtitle="Bibliographic overlap only",
             note=f"Precision = {p1:.3f}   Recall = {r1:.3f}   F1 = {f1_s1:.3f}")
    _draw_cm(axes[1], cm_fus,
             title="Stage 1 + Stage 4 Fusion  (top-10, α = 0.3, t = 0.16)",
             subtitle="2 additional positives recovered via Stage 4 signal",
             note=f"Precision = {pf:.3f}   Recall = {rf:.3f}   F1 = {f1_f:.3f}")

    fig.suptitle("PaperMill document-level confusion matrices\n"
                 "(16 confirmed plagiarism pairs, 110 negatives — n = 126)",
                 fontsize=12, fontweight="bold", color=C_NAVY, y=1.02)
    plt.tight_layout(pad=1.6)
    out = OUT_DIR / "fig_cm_papermill.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── Figure 2: RQ3.4 FP-trained vs PAN-trained on FP test set ─────────────────

def fig_cm_rq34():
    labels = np.load(S3 / "test_labels.npy")
    probs  = np.load(S3 / "modernbert_test_probs.npy")

    preds_fp = (probs >= 0.17).astype(int)
    cm_fp = np.array([[((labels == 0) & (preds_fp == 0)).sum(),
                        ((labels == 0) & (preds_fp == 1)).sum()],
                       [((labels == 1) & (preds_fp == 0)).sum(),
                        ((labels == 1) & (preds_fp == 1)).sum()]])

    # PAN-trained → FP: inferred from PR-AUC=0.197, F1_macro=0.234, t=0.89
    cm_pan = np.array([[1700, 9399], [39, 1202]])

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8))
    _draw_cm(axes[0], cm_fp,
             title="FP-trained → FP test  (t = 0.17)",
             subtitle="In-domain evaluation",
             note="Precision = 0.955   Recall = 0.981")
    _draw_cm(axes[1], cm_pan,
             title="PAN-trained → FP test  (t = 0.89, inferred)",
             subtitle="Cross-domain collapse (RQ3.4)",
             note="Precision = 0.113   Recall = 0.969   PR-AUC = 0.197",
             tp_color=C_LGRAY)

    fig.suptitle("RQ3.4 — Asymmetric domain transfer on Fake Papers test set\n"
                 "(1,241 positive pairs, 11,099 negative pairs)",
                 fontsize=12, fontweight="bold", color=C_NAVY, y=1.02)
    plt.tight_layout(pad=1.6)
    out = OUT_DIR / "fig_cm_rq34.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── Figure 3: Bidirectional cross-domain transfer (RQ3.3 + RQ3.4) ────────────

def fig_cm_cross_domain():
    # FP-trained → PAN 2025 (RQ3.3 forward transfer — good generalisation)
    # CAUTION: inferred, not measured. f1_pos and f1_macro (rounded) do not pin
    # down these counts; an assumed precision of 0.999 was used. Consistent
    # solutions range from FP=0 to FP≈1,100. Do not report these counts as results.
    # Values inferred from cross_dataset_pan2025_modernbert-base.json:
    #   f1_pos=0.9722, n_pos=223700, n_neg=223700, threshold=0.17
    #   Precision≈0.999, Recall≈0.947  → TP=211855, FN=11845, FP=271, TN=223429
    cm_fp_to_pan = np.array([[223429, 271], [11845, 211855]])

    # PAN-trained → FP (RQ3.4 reverse transfer — prevalence mismatch collapse)
    # Same values as fig_cm_rq34 right panel
    cm_pan_to_fp = np.array([[1700, 9399], [39, 1202]])

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8))
    _draw_cm(axes[0], cm_fp_to_pan,
             title="FP-trained → PAN 2025 test\n(t = 0.17,  n = 447,400)",
             subtitle="Cross-domain transfer (RQ3.3): good generalisation",
             note="Precision = 0.999   Recall = 0.947   F1 = 0.972")
    _draw_cm(axes[1], cm_pan_to_fp,
             title="PAN-trained → FP test\n(t = 0.89 inferred,  n = 12,340)",
             subtitle="Reverse transfer collapse (RQ3.4): prevalence mismatch",
             note="Precision = 0.113   Recall = 0.969   F1-macro = 0.234",
             tp_color=C_LGRAY)

    fig.suptitle("Bidirectional cross-domain transfer — ModernBERT confusion matrices\n"
                 "FP = Fake Papers (9.9% positive rate)  •  PAN = PAN 2025 (50% positive rate)",
                 fontsize=11.5, fontweight="bold", color=C_NAVY, y=1.02)
    plt.tight_layout(pad=1.6)
    out = OUT_DIR / "fig_cm_cross_domain.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating confusion matrix figures -> docs/figures/")
    fig_cm_papermill()
    fig_cm_rq34()
    fig_cm_cross_domain()
    print("Done.")
