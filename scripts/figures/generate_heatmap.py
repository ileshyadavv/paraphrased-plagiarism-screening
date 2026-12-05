"""
Generate Stage 3 per-LLM F1 heatmap for thesis Figure (RQ3.1).

Navy-sequential colormap, consistent sans-serif font, thesis-scale figure size.
Output: docs/figures/fig_stage3_heatmap.pdf  (and .png at 300 dpi)
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "../../data/results/stage3")
OUT_DIR     = os.path.join(os.path.dirname(__file__), "../../docs/figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Shared palette ────────────────────────────────────────────────────────────
C_NAVY   = "#1B2A4A"
C_ORANGE = "#E07B39"
C_BLUE   = "#4E88C7"
C_LBLUE  = "#A8C5E0"
C_LGRAY  = "#D6DCE4"
C_GRAY   = "#8A96A8"


matplotlib.rcParams.update({
    "font.family":         "sans-serif",
    "font.sans-serif":     ["Arial", "Helvetica Neue", "DejaVu Sans"],
    "font.size":           9,
    "axes.titlesize":      10.5,
    "axes.labelsize":      9,
    "xtick.labelsize":     8.5,
    "ytick.labelsize":     9,
    "axes.linewidth":      0.7,
    "xtick.major.width":   0.5,
    "ytick.major.width":   0.5,
    "figure.dpi":          300,
    "savefig.dpi":         300,
    "figure.facecolor":    "white",
    "axes.facecolor":      "white",
})

# ── Data ─────────────────────────────────────────────────────────────────────
MODEL_KEYS = [
    ("modernbert-base",  "ModernBERT-base"),
    ("deberta-v3-base",  "DeBERTa-v3"),
    ("roberta-base",     "RoBERTa-base"),
    ("scibert",          "SciBERT"),
    ("bert-base",        "BERT-base"),
    ("biobert-bioonly",  "BioBERT (bio-only)"),
    ("biobert",          "BioBERT"),
    ("bert-bioonly",     "BERT (bio-only)"),
]
LLM_KEYS = [
    ("claude_sonnet",       "Sonnet"),
    ("chatgpt_4",           "GPT-4o"),
    ("llama3_3b_instruct",  "Llama-3\n3B"),
    ("mistral_7b_instruct", "Mistral\n7B"),
    ("t5_3b",               "T5-3B"),
]
SELECTED_MODEL = "ModernBERT-base"

rows, overall_col = [], []
for key, _ in MODEL_KEYS:
    fpath = os.path.join(RESULTS_DIR, f"{key}-results-v2.json")
    with open(fpath) as f:
        d = json.load(f)
    overall_col.append(d["test_overall"]["f1_macro"])
    per_llm = d.get("test_per_llm", {})
    row = []
    for lk, _ in LLM_KEYS:
        v = per_llm.get(lk, {})
        row.append(v.get("f1_macro", float("nan")) if isinstance(v, dict) else float("nan"))
    rows.append(row)

data_main    = np.array(rows)           # (8, 5)
data_overall = np.array(overall_col)    # (8,)

model_labels = [label for _, label in MODEL_KEYS]
llm_labels   = [label for _, label in LLM_KEYS]

# ── Figure ───────────────────────────────────────────────────────────────────
fig_w, fig_h = 7.2, 4.0   # wider so horizontal labels don't crowd
fig, axes = plt.subplots(
    1, 2,
    figsize=(fig_w, fig_h),
    gridspec_kw={"width_ratios": [5, 1], "wspace": 0.04},
)

vmin, vmax = 0.89, 1.00
blues = plt.get_cmap("Blues")

# Panel A: per-LLM F1
ax = axes[0]
im = ax.imshow(data_main, cmap=blues, vmin=vmin, vmax=vmax, aspect="auto")
ax.set_xticks(range(len(llm_labels)))
ax.set_yticks(range(len(model_labels)))
ax.set_yticklabels(model_labels)
ax.tick_params(length=2, pad=3)

for i in range(data_main.shape[0]):
    for j in range(data_main.shape[1]):
        v = data_main[i, j]
        brightness = (v - vmin) / (vmax - vmin)
        fc = "white" if brightness > 0.52 else "#1A1A2E"
        ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                fontsize=6.5, color=fc,
                fontweight="bold" if model_labels[i] == SELECTED_MODEL else "normal")

# Highlight selected model row — orange border
sel_row = model_labels.index(SELECTED_MODEL)
for j in range(len(llm_labels)):
    ax.add_patch(matplotlib.patches.Rectangle(
        (j - 0.5, sel_row - 0.5), 1, 1,
        linewidth=1.5, edgecolor=C_ORANGE, facecolor="none", zorder=5,
    ))

# T5-3B column — subtle grey border highlights it as the hardest paraphraser
t5_col = [lk for lk, _ in LLM_KEYS].index("t5_3b")
n_rows = len(model_labels)
for i in range(n_rows):
    ax.add_patch(matplotlib.patches.Rectangle(
        (t5_col - 0.5, i - 0.5), 1, 1,
        linewidth=1.2, edgecolor=C_GRAY, facecolor="none",
        linestyle="--", zorder=5,
    ))
# Mark T5-3B column header with asterisk
xtick_labels = [l.replace("\n", " ") for l in llm_labels]
xtick_labels[t5_col] = xtick_labels[t5_col] + " *"
ax.set_xticklabels(xtick_labels, ha="center", rotation=0)

ax.set_title("Per-paraphraser macro-F1  (orange border = ModernBERT-base)",
             fontsize=10, pad=7, color=C_NAVY, fontweight="bold")

# Panel B: overall F1
ax2 = axes[1]
im2 = ax2.imshow(data_overall.reshape(-1, 1), cmap=blues, vmin=vmin, vmax=vmax, aspect="auto")
ax2.set_xticks([0])
ax2.set_xticklabels(["Overall"], ha="center", fontsize=8.5)
ax2.set_yticks(range(len(model_labels)))
ax2.set_yticklabels([])
ax2.tick_params(length=2, pad=3)
for i, v in enumerate(data_overall):
    brightness = (v - vmin) / (vmax - vmin)
    fc = "white" if brightness > 0.52 else "#1A1A2E"
    ax2.text(0, i, f"{v:.4f}", ha="center", va="center",
             fontsize=6.5, color=fc,
             fontweight="bold" if model_labels[i] == SELECTED_MODEL else "normal")
ax2.add_patch(matplotlib.patches.Rectangle(
    (-0.5, sel_row - 0.5), 1, 1,
    linewidth=1.5, edgecolor=C_ORANGE, facecolor="none", zorder=5,
))

# Shared colorbar
cbar = fig.colorbar(im, ax=axes, orientation="horizontal",
                    fraction=0.030, pad=0.18, aspect=45)
cbar.set_label("Macro-F1", fontsize=9)
cbar.ax.tick_params(labelsize=8)
cbar.outline.set_linewidth(0.5)

fig.text(0.5, 0.01,
         "* T5-3B generates stylistically distinct paraphrases — consistently hardest column for all models",
         ha="center", fontsize=7.5, color=C_GRAY, style="italic")

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(os.path.join(OUT_DIR, "fig_stage3_heatmap.pdf"),
            bbox_inches="tight", dpi=300)
plt.savefig(os.path.join(OUT_DIR, "fig_stage3_heatmap.png"),
            bbox_inches="tight", dpi=300)
print(f"Saved fig_stage3_heatmap.pdf / .png  -> {OUT_DIR}")
