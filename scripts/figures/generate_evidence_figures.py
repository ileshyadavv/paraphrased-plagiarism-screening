"""
Generate two high-impact evidence figures.

Figure 5: fig_stage1_evidence.png
  — Shared reference count strip/violin plot: positives (n=16) vs.
    hard negatives (n=35) vs. medium+easy negatives.
  — Makes the "bibliographic fingerprint" story visual and compelling.

Figure 6: fig_pipeline_progression.png
  — Four-stage pipeline PR-AUC waterfall on PaperMill (n=126).
  — Shows Stage 1 → Stage 4 standalone → Fusion contribution.
  — Includes CI₉₅ bars to convey uncertainty.

Run: .venv/bin/python3 scripts/figures/generate_evidence_figures.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import polars as pl
from pathlib import Path

OUT  = Path("docs/figures")
OUT.mkdir(exist_ok=True)

# ── Shared palette ────────────────────────────────────────────────────────────
C_NAVY   = "#1B2A4A"   # primary navy   — hard negatives / Stage 1
C_ORANGE = "#E07B39"   # warm orange    — positives / Stage 4
C_BLUE   = "#4E88C7"   # medium blue    — medium negatives
C_LBLUE  = "#A8C5E0"   # light blue     — easy negatives / CI bands
C_LGRAY  = "#D6DCE4"   # light grey     — grid / light fills
C_GRAY   = "#8A96A8"   # mid grey       — baselines / annotations

C_POS  = C_ORANGE  # confirmed plagiarism — orange stands out
C_HARD = C_NAVY    # hard negatives — navy (contrasts well vs orange)
C_MED  = C_BLUE    # medium + easy negatives — blue
C_S1   = C_BLUE          # Stage 1
C_S4   = C_ORANGE        # Stage 4
C_FUSE = "#2EAA7B"       # Fusion — teal, visually distinct from S1 and S4
C_RAND = C_GRAY    # random baseline

# ── Shared RC params ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":         "sans-serif",
    "font.sans-serif":     ["Arial", "Helvetica Neue", "DejaVu Sans"],
    "font.size":           11,
    "axes.titlesize":      12,
    "axes.labelsize":      11,
    "xtick.labelsize":     10,
    "ytick.labelsize":     10,
    "legend.fontsize":     9.5,
    "legend.framealpha":   0.95,
    "legend.edgecolor":    C_LGRAY,
    "legend.borderpad":    0.5,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.linewidth":      0.9,
    "xtick.major.width":   0.7,
    "ytick.major.width":   0.7,
    "xtick.major.size":    3.5,
    "ytick.major.size":    3.5,
    "figure.dpi":          300,
    "savefig.dpi":         300,
    "figure.facecolor":    "white",
    "axes.facecolor":      "white",
})


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — Stage 1 bibliographic fingerprint (shared reference counts)
# ─────────────────────────────────────────────────────────────────────────────
df = pl.read_parquet("data/results/papermill/stage1_eval_all_pairs.parquet")

pos_n   = df.filter(pl.col("label") == 1)["n_shared"].to_list()
hard_n  = df.filter((pl.col("label") == 0) & (pl.col("tier") == "hard"))["n_shared"].to_list()
med_n   = df.filter((pl.col("label") == 0) & (pl.col("tier") == "medium"))["n_shared"].to_list()
easy_n  = df.filter((pl.col("label") == 0) & (pl.col("tier") == "easy"))["n_shared"].to_list()

groups  = [pos_n, hard_n, med_n + easy_n]
g_labels = [
    f"Confirmed plagiarism\n(n={len(pos_n)})",
    f"Hard negatives\n(n={len(hard_n)})",
    f"Medium + easy neg.\n(n={len(med_n)+len(easy_n)})",
]
g_colors = [C_POS, C_HARD, C_MED]
g_means  = [np.mean(g) for g in groups]

fig, ax = plt.subplots(figsize=(7.0, 5.0))

rng = np.random.default_rng(42)
xpos = [0, 1, 2]

for xi, grp, col in zip(xpos, groups, g_colors):
    jitter = rng.uniform(-0.18, 0.18, size=len(grp))
    ax.scatter(xi + jitter, grp, color=col, alpha=0.72, s=55,
               zorder=4, edgecolors="white", linewidths=0.7)

# Mean lines
for xi, mean, col in zip(xpos, g_means, g_colors):
    ax.hlines(mean, xi - 0.28, xi + 0.28, colors=col, lw=3.2,
              zorder=5, linestyle="-")
    ax.text(xi + 0.33, mean,
            f"μ={mean:.1f}", va="center", ha="left",
            fontsize=9.5, color=col, fontweight="bold")

# Annotate the one hard-negative outlier (n_shared=31)
outlier_val = max(hard_n)
ax.annotate(
    f"n={outlier_val}\n(same subfield,\nno plagiarism)",
    xy=(1 + 0.0, outlier_val),
    xytext=(1.55, outlier_val + 4),
    arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.1),
    fontsize=8.5, color=C_GRAY, va="center",
)

ax.set_xticks(xpos)
ax.set_xticklabels(g_labels, fontsize=10)
ax.set_ylabel("Shared reference count", fontsize=11)
ax.set_ylim(-3, 92)
ax.set_xlim(-0.5, 2.9)
ax.yaxis.grid(True, color="#E8ECF0", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

pos_mean = g_means[0]
neg_mean = g_means[2]
ratio    = round(pos_mean / neg_mean)
ax.set_title(
    f"Bibliographic fingerprint: confirmed plagiarism pairs share\n"
    f"{ratio}× more references than same-journal negatives "
    f"(μ = {pos_mean:.1f} vs. {neg_mean:.1f})",
    fontsize=12, fontweight="bold", pad=12, color=C_NAVY,
)

legend_handles = [
    mlines.Line2D([], [], color=col, lw=3.2, label=f"{lbl} (mean line)")
    for col, lbl in zip(g_colors, ["Positive", "Hard neg.", "Med+easy neg."])
]
legend_handles.append(
    plt.scatter([], [], color=C_GRAY, alpha=0.72, s=55, edgecolors="white",
                linewidths=0.7, label="Individual pairs (jittered)")
)
ax.legend(handles=legend_handles, frameon=True, fontsize=9, loc="upper right")

plt.tight_layout(pad=1.2)
plt.savefig(OUT / "fig_stage1_evidence.png", bbox_inches="tight")
plt.close()
print("Saved fig_stage1_evidence.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 — Pipeline PR-AUC: full-system vs. text-available (dual-bar)
# Shows the coverage-vs-classifier-quality story visually
# ─────────────────────────────────────────────────────────────────────────────
d     = json.load(open("data/results/papermill/papermill_stage4_full_eval.json"))
d_txt = json.load(open("data/results/papermill/papermill_stage4_text_only_eval.json"))

# Full-system data (n=126, 16 pos; 7 text-missing imputed R=0)
stages_full = [
    (d["stage1_pr_auc"],
     [0.595, 0.943],
     C_S1),
    (d["stage4"]["top10"]["pr_auc"],
     d["stage4"]["top10"]["ci95"],
     C_S4),
    (d["stage4"]["top10"]["fusion"]["alpha_0.3"]["pr_auc"],
     d["stage4"]["top10"]["fusion"]["alpha_0.3"]["ci95"],
     C_FUSE),
]
# Text-available data (n=96, 9 pos; text-missing omitted)
stages_txt = [
    (d_txt["results"]["stage1_alone"]["pr_auc"],
     d_txt["results"]["stage1_alone"]["ci95"],
     C_S1),
    (d_txt["results"]["top10"]["pr_auc"],
     d_txt["results"]["top10"]["ci95"],
     C_S4),
    (d_txt["results"]["top10"]["fusion"]["alpha_0.3"]["pr_auc"],
     d_txt["results"]["top10"]["fusion"]["alpha_0.3"]["ci95"],
     C_FUSE),
]
labels = ["Stage 1\nContainment", "Stage 4\nTop-10 mean", "Late fusion\n(top-10+S1, α=0.3)"]

x     = np.array([0.0, 2.0, 4.0])
W     = 0.72
GAP   = 0.08
off_f = -(W + GAP) / 2   # full-system bar offset (left)
off_t =  (W + GAP) / 2   # text-available bar offset (right)

fig, ax = plt.subplots(figsize=(9.0, 5.4))

for i, ((vf, cf, col), (vt, ct, _)) in enumerate(zip(stages_full, stages_txt)):
    xi = x[i]

    # Full-system: solid bar
    ax.bar(xi + off_f, vf, W, color=col, alpha=0.90,
           zorder=3, edgecolor="white", linewidth=0.6)
    elo = vf - cf[0]; ehi = cf[1] - vf
    ax.errorbar(xi + off_f, vf, yerr=[[elo], [ehi]],
                fmt="none", color="#333333", capsize=6, lw=1.8, zorder=5)
    ax.text(xi + off_f, vf + ehi + 0.020,
            f"{vf:.3f}", ha="center", fontsize=9.5, fontweight="bold", color=col)

    # Text-available: lighter bar with diagonal hatch
    ax.bar(xi + off_t, vt, W, color=col, alpha=0.38,
           hatch="///", edgecolor=col, linewidth=0.9, zorder=3)
    elo_t = vt - ct[0]; ehi_t = ct[1] - vt
    ax.errorbar(xi + off_t, vt, yerr=[[elo_t], [ehi_t]],
                fmt="none", color="#333333", capsize=6, lw=1.8, zorder=5)
    ax.text(xi + off_t, vt + ehi_t + 0.020,
            f"{vt:.3f}", ha="center", fontsize=9.5, fontweight="bold", color=col, alpha=0.85)

    # Δ annotation for Stage 4 top-10 (the key insight)
    if i == 1:
        ax.annotate(
            f"+{(vt - vf)*100:.0f} pp\nwhen text\nexists",
            xy=(xi + off_t, vt + ehi_t + 0.09),
            fontsize=9, ha="center", color=C_ORANGE,
            fontweight="bold",
        )

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10.5)
ax.set_xlim(-0.9, 5.0)
ax.set_ylabel("PR-AUC", fontsize=11)
ax.set_ylim(0, 1.44)
ax.yaxis.grid(True, color="#E8ECF0", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# Random baselines — labels placed at left margin, horizontal text
C_RAND_LABEL = "#3A3A4A"   # near-black for legibility against white background
ax.axhline(16 / 126, color=C_RAND, lw=1.0, ls=":", zorder=2)
ax.text(-0.84, 16/126 + 0.018, "random (full)", fontsize=9.0, color=C_RAND_LABEL, ha="left")
ax.axhline(9 / 96, color=C_RAND, lw=1.0, ls="--", zorder=2)
ax.text(-0.84, 9/96 - 0.038, "random (text)", fontsize=9.0, color=C_RAND_LABEL, ha="left")

# Legend
leg = [
    mpatches.Patch(facecolor=C_GRAY, alpha=0.90,
                   label="Full system (n=126, 16 pos; text-missing imputed R=0)"),
    mpatches.Patch(facecolor=C_GRAY, alpha=0.38, hatch="///", edgecolor=C_GRAY,
                   label="Text-available only (n=96, 9 pos; text-missing omitted)"),
]
ax.legend(handles=leg, fontsize=9, loc="upper left", frameon=True, framealpha=0.95,
          edgecolor=C_LGRAY)

ax.set_title(
    "Coverage limits performance, not classifier quality\n"
    "Stage 4 PR-AUC: 0.605 → 0.977 when text-missing pairs removed  "
    "(CI95 from 2,000 bootstrap resamples)",
    fontsize=11.5, fontweight="bold", pad=12, color=C_NAVY,
)

plt.tight_layout(pad=1.2)
plt.savefig(OUT / "fig_pipeline_progression.png", bbox_inches="tight")
plt.close()
print("Saved fig_pipeline_progression.png")

print("\nAll evidence figures saved to docs/figures/")
