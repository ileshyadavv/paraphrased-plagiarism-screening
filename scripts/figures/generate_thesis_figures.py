"""
Generate thesis figures.

Run: .venv/bin/python3 scripts/figures/generate_thesis_figures.py

Outputs:
  docs/figures/fig_cross_dataset_comparison.png  — generalisation gap vs prior work (Figure 1)
  docs/figures/fig_llm_class_imbalance.png       — LLM vs PLM driven by prevalence  (Figure 2)
  docs/figures/fig_arch_progression.png          — BERT→ModernBERT dot plot + CI    (Figure 3, RQ3.1)
  docs/figures/fig_cross_dataset_heatmap.png     — cross-dataset matrix + obfuscation (Figure 4, RQ3.3)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

RESULTS = Path("data/results/stage3")
OUT     = Path("docs/figures")
OUT.mkdir(exist_ok=True)

# ── Shared palette ────────────────────────────────────────────────────────────
C_NAVY   = "#1B2A4A"   # primary navy   — ModernBERT / this work / PLM
C_ORANGE = "#E07B39"   # warm orange    — positive class / highlights / Stage 4
C_BLUE   = "#4E88C7"   # medium blue    — DeBERTa-v3 / secondary series
C_LBLUE  = "#A8C5E0"   # light blue     — BERT-base / tertiary series
C_LGRAY  = "#D6DCE4"   # light grey     — SciBERT / grid / light fills
C_GRAY   = "#8A96A8"   # mid grey       — BioBERT / baselines / annotations

# Semantic aliases
C_OURS  = C_ORANGE
C_PRIOR = C_BLUE
C_PLM   = C_NAVY
C_LLM   = C_BLUE
C_LLM2  = C_GRAY

# Per-model colors — arch progression + cross-dataset figures
COLOR = {
    "ModernBERT":   C_NAVY,
    "DeBERTa-v3":   C_BLUE,
    "RoBERTa-base": C_ORANGE,
    "BERT-base":    C_LBLUE,
    "SciBERT":      C_GRAY,
    "BioBERT":      C_LGRAY,
}

# Navy sequential colormap for heatmaps
NAVY_CMAP = LinearSegmentedColormap.from_list(
    "navy_seq", ["#EEF2F8", "#A8C5E0", "#4E88C7", "#1B2A4A"], N=256
)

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


# ── data helpers ──────────────────────────────────────────────────────────────
def load_indomain(fname):
    d = json.load(open(RESULTS / fname))
    t = d.get("test_overall", {})
    return {
        "pr":    t["pr_auc"],
        "pr_ci": t.get("pr_auc_ci95", [None, None]),
        "f1":    t["f1_macro"],
        "f1_ci": t.get("f1_ci95",     [None, None]),
    }

def load_cross(dataset, model_key):
    d = json.load(open(RESULTS / f"cross_dataset_{dataset}_{model_key}.json"))
    o = d["overall"]
    return {
        "pr":      o["pr_auc"],
        "f1":      o["f1_macro"],
        "by_obf":  d.get("by_obfuscation", {}),
        "by_type": d.get("by_type", {}),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Cross-dataset generalisation gap (prior work vs this work)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.5, 4.4))

x = np.array([0.0, 1.8])
w = 0.36
internal = [0.996, 0.982]
cross    = [0.314, 0.973]
xlabels  = ["Prior work\n(DAGPap22 → SynSciPass)", "This work\n(Fake Papers → PAN 2025)"]

b_int = ax.bar(x - w/2, internal, w, color=[C_PRIOR, C_PLM], alpha=0.90,
               zorder=3, edgecolor="white", linewidth=0.6)
b_cro = ax.bar(x + w/2, cross, w, color=[C_PRIOR, C_OURS], alpha=0.50,
               zorder=3, edgecolor="white", linewidth=0.6, hatch=["//", ""])

for bar in list(b_int) + list(b_cro):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.009,
            f"{h:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            color="#1A1A2E")

for i, (xi, iv, cv) in enumerate(zip(x, internal, cross)):
    drop = iv - cv
    if abs(drop) > 0.3:
        ax.annotate("", xy=(xi + w/2, cv + 0.055), xytext=(xi - w/2, iv - 0.015),
                    arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.8, mutation_scale=11))
        ax.text(xi + 0.04, (iv + cv) / 2 + 0.01,
                f"−{abs(drop):.2f}\n({abs(drop)*100:.0f} pp)",
                fontsize=9, va="center", ha="left", fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_LGRAY, alpha=0.95))
    else:
        top = max(iv, cv)
        tick_bottom = top + 0.032
        bracket_y   = top + 0.062
        for bx in [xi - w/2, xi + w/2]:
            ax.plot([bx, bx], [tick_bottom, bracket_y], color=C_NAVY, lw=1.2)
        ax.plot([xi - w/2, xi + w/2], [bracket_y, bracket_y], color=C_NAVY, lw=1.2)
        ax.text(xi, bracket_y + 0.014,
                f"−{abs(drop):.3f} ({abs(drop)*100:.1f} pp)",
                fontsize=9, va="bottom", ha="center", fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_LGRAY, alpha=0.95))

ax.set_ylabel("Macro-F1", fontsize=11)
ax.set_ylim(0, 1.20)
ax.set_xticks(x)
ax.set_xticklabels(xlabels, fontsize=10)
ax.axhline(0.5, color=C_GRAY, lw=0.9, ls=":", alpha=0.7)
ax.yaxis.grid(True, color="#E8ECF0", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)
ax.legend(
    handles=[
        mpatches.Patch(facecolor=C_GRAY, alpha=0.90, label="Internal test set"),
        mpatches.Patch(facecolor=C_GRAY, alpha=0.50, hatch="//", label="Cross-dataset transfer"),
        plt.Line2D([0], [0], color=C_GRAY, lw=1.2, ls=":", alpha=0.8, label="Random baseline (F1 = 0.5)"),
    ],
    frameon=True, fontsize=9.5, loc="lower right",
)
ax.set_title(
    "Cross-dataset generalisation: 68 pp collapse (prior work) vs. 0.9 pp (this work)",
    fontsize=12, fontweight="bold", pad=12, color=C_NAVY,
)
plt.tight_layout(pad=1.2)
plt.savefig(OUT / "fig_cross_dataset_comparison.png", bbox_inches="tight")
plt.close()
print("Saved fig_cross_dataset_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: LLM vs fine-tuned PLM — gap driven by class imbalance
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8), sharey=True,
                          gridspec_kw={"wspace": 0.06})

def _bar_panel(ax, title, subtitle, models, f1s, colors, annotation,
               ann_color, ann_pos, show_ylabel):
    bars = ax.bar(models, f1s, color=colors, alpha=0.90, width=0.48,
                  zorder=3, edgecolor="white", linewidth=0.6)
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold",
                color="#1A1A2E")
    ax.set_ylim(0.35, 1.18)
    ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, fontweight="bold", pad=8,
                 color=C_NAVY)
    if show_ylabel:
        ax.set_ylabel("Macro-F1", fontsize=11)
    ax.yaxis.grid(True, color="#E8ECF0", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    x0, x1, y0, y1 = ann_pos
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="<->", color=ann_color, lw=2.0))
    ax.text((x0 + x1) / 2 + 0.13, (y0 + y1) / 2, annotation,
            ha="left", va="center", fontsize=9.5, color=ann_color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=C_LGRAY, alpha=0.95))

_bar_panel(
    axes[0], "Fake Papers (in-domain)", "9.9% positive rate",
    ["ModernBERT\n(fine-tuned)", "Sonnet simple\nfew-shot", "Haiku simple\nfew-shot"],
    [0.982, 0.872, 0.819], [C_PLM, C_BLUE, C_ORANGE],
    "11 pp gap", C_ORANGE, ann_pos=(0 - 0.225, 1 - 0.225, 0.982, 0.872), show_ylabel=True,
)
_bar_panel(
    axes[1], "PAN 2025 (cross-domain)", "50% positive rate",
    ["ModernBERT\n(cross-trained)", "Haiku simple\nfew-shot", "Sonnet simple\nfew-shot"],
    [0.973, 0.977, 0.972], [C_PLM, C_ORANGE, C_BLUE],
    "<1 pp gap", C_NAVY, ann_pos=(0 - 0.225, 1 - 0.225, 0.977, 0.973), show_ylabel=False,
)
fig.legend(
    handles=[
        mpatches.Patch(color=C_PLM,    alpha=0.90, label="Fine-tuned PLM (ModernBERT)"),
        mpatches.Patch(color=C_BLUE,   alpha=0.90, label="Prompted LLM — Sonnet simple few-shot"),
        mpatches.Patch(color=C_ORANGE, alpha=0.90, label="Prompted LLM — Haiku simple few-shot"),
    ],
    loc="lower center", ncol=3, frameon=True, fontsize=9,
    bbox_to_anchor=(0.5, 0.01), edgecolor=C_LGRAY,
)
fig.suptitle(
    "LLM vs. fine-tuned PLM: gap driven by class imbalance, not model capability",
    fontsize=12, fontweight="bold", y=1.01, color=C_NAVY,
)
plt.subplots_adjust(bottom=0.18)
plt.savefig(OUT / "fig_llm_class_imbalance.png", bbox_inches="tight")
plt.close()
print("Saved fig_llm_class_imbalance.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: Architecture progression — Cleveland dot plot with CI₉₅  (RQ3.1)
# ─────────────────────────────────────────────────────────────────────────────
ARCH_CFGS = [
    ("ModernBERT",   "modernbert-base-results-v2.json",  5),
    ("DeBERTa-v3",   "deberta-v3-base-results-v2.json",  4),
    ("RoBERTa-base", "roberta-base-results-v2.json",     3),
    ("BERT-base",    "bert-base-results-v2.json",        2),
]
DAPT_CFGS = [
    ("SciBERT",  "scibert-results-v2.json",  0),
    ("BioBERT",  "biobert-results-v2.json", -1),
]

arch_data = [(lbl, load_indomain(f), y) for lbl, f, y in ARCH_CFGS]
dapt_data = [(lbl, load_indomain(f), y) for lbl, f, y in DAPT_CFGS]

fig, (ax_pr, ax_f1) = plt.subplots(
    1, 2, figsize=(10.0, 4.2), gridspec_kw={"wspace": 0.04}, sharey=True,
)

y_all   = [y for _, _, y in arch_data] + [y for _, _, y in dapt_data]
lbl_all = [l for l, _, _ in arch_data] + [l for l, _, _ in dapt_data]

for ax, metric, ci_key, xlabel, xlim in [
    (ax_pr, "pr", "pr_ci", "PR-AUC",   (0.960, 1.012)),
    (ax_f1, "f1", "f1_ci", "Macro-F1", (0.948, 1.003)),
]:
    pad = (xlim[1] - xlim[0]) * 0.013

    arch_vals, arch_ys = [], []
    for lbl, data, ypos in arch_data:
        v  = data[metric]
        ci = data[ci_key]
        c  = COLOR[lbl]
        lo_err = (v - ci[0]) if ci[0] is not None else 0.0
        hi_err = (ci[1] - v) if ci[1] is not None else 0.0
        ax.errorbar(v, ypos, xerr=[[lo_err], [hi_err]],
                    color=c, capsize=4, linewidth=1.5, zorder=4)
        ax.scatter(v, ypos, color=c, s=95, zorder=5,
                   edgecolors="white", linewidths=1.0)
        ci_hi = ci[1] if ci[1] is not None else v
        ax.text(ci_hi + pad, ypos, f"{v:.4f}",
                va="center", ha="left", fontsize=8.5, color=c, fontweight="bold")
        arch_vals.append(v)
        arch_ys.append(ypos)

    ax.plot(arch_vals, arch_ys, color=C_LGRAY, lw=1.0, ls="--", zorder=2)

    for lbl, data, ypos in dapt_data:
        v  = data[metric]
        ci = data[ci_key]
        c  = COLOR[lbl]
        lo_err = (v - ci[0]) if ci[0] is not None else 0.0
        hi_err = (ci[1] - v) if ci[1] is not None else 0.0
        ax.errorbar(v, ypos, xerr=[[lo_err], [hi_err]],
                    color=c, capsize=4, linewidth=1.2, zorder=4)
        ax.scatter(v, ypos, color=c, s=70, zorder=5,
                   marker="s", edgecolors="white", linewidths=1.0)
        ci_hi = ci[1] if ci[1] is not None else v
        ax.text(ci_hi + pad, ypos, f"{v:.4f}",
                va="center", ha="left", fontsize=8.5, color=c)

    sep_y = 1.0
    ax.axhline(sep_y, color=C_LGRAY, lw=1.2, ls="-", zorder=1)
    ax.text(xlim[0] + (xlim[1] - xlim[0]) * 0.02, sep_y + 0.12,
            "Domain pre-training variants →",
            fontsize=8, color=C_GRAY, style="italic", va="bottom")

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_xlim(xlim)
    ax.set_ylim(-1.8, 5.8)
    ax.set_yticks(y_all)
    ax.set_yticklabels(lbl_all, fontsize=10)
    ax.xaxis.grid(True, color="#E8ECF0", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)

ax_f1.tick_params(labelleft=False, left=False)

arch_m = plt.scatter([], [], color=C_GRAY, s=80, edgecolors="white",
                     label="Architectural progression (●)")
dapt_m = plt.scatter([], [], color=C_GRAY, s=65, marker="s", edgecolors="white",
                     label="Domain pre-training (■)")
fig.legend(handles=[arch_m, dapt_m], loc="lower center", ncol=2,
           frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, -0.04), edgecolor=C_LGRAY)

fig.suptitle(
    "Architecture progression: BERT → ModernBERT  |  CI$_{95}$ from 2,000 bootstrap resamples\n"
    "Trained and evaluated on Fake Papers test set (12,340 pairs, 9.9% positive rate)",
    fontsize=11, fontweight="bold", y=1.03, color=C_NAVY,
)
plt.savefig(OUT / "fig_arch_progression.png", bbox_inches="tight")
plt.close()
print("Saved fig_arch_progression.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4: Cross-dataset performance matrix + PAN obfuscation breakdown (RQ3.3)
# ─────────────────────────────────────────────────────────────────────────────
XDS_CFGS = [
    ("BERT-base",  "bert-base-results-v2.json",       "bert-base"),
    ("BioBERT",    "biobert-results-v2.json",          "biobert"),
    ("DeBERTa-v3", "deberta-v3-base-results-v2.json", "deberta-v3-base"),
    ("ModernBERT", "modernbert-base-results-v2.json", "modernbert-base"),
]

xds_rows = []
for lbl, ind_f, mk in XDS_CFGS:
    ind = load_indomain(ind_f)
    pan = load_cross("pan2025",   mk)
    plb = load_cross("plagbench", mk)
    xds_rows.append({
        "label":      lbl,
        "color":      COLOR[lbl],
        "f1":         [ind["f1"],  pan["f1"],  plb["f1"]],
        "pr":         [ind["pr"],  pan["pr"],  plb["pr"]],
        "pan_by_obf": pan["by_obf"],
    })

f1_matrix = np.array([r["f1"] for r in xds_rows])
pr_matrix = np.array([r["pr"] for r in xds_rows])

model_labels   = [r["label"] for r in xds_rows]
dataset_labels = ["Fake Papers\n(in-domain)\n12,340 pairs",
                  "PAN 2025\n(cross-domain)\n446,600 pairs",
                  "PlagBench\n(cross-domain)\n1,080 pairs"]

fig, (ax_heat, ax_obf) = plt.subplots(
    1, 2, figsize=(12.5, 4.4),
    gridspec_kw={"width_ratios": [3, 2], "wspace": 0.48},
)

# ── Heatmap ──────────────────────────────────────────────────────────────────
im = ax_heat.imshow(f1_matrix, aspect="auto", cmap="Blues", vmin=0.68, vmax=0.99)
cbar = plt.colorbar(im, ax=ax_heat, shrink=0.90, pad=0.02)
cbar.set_label("Macro-F1", fontsize=10)
cbar.ax.tick_params(labelsize=9)
cbar.outline.set_linewidth(0.5)

for i in range(len(model_labels)):
    for j in range(3):
        f1 = f1_matrix[i, j]
        pr = pr_matrix[i, j]
        brightness = (f1 - 0.68) / (0.99 - 0.68)
        txt_color = "white" if brightness > 0.60 else C_NAVY
        ax_heat.text(j, i, f"PR={pr:.3f}\nF1={f1:.3f}",
                     ha="center", va="center", fontsize=8.5,
                     color=txt_color, fontweight="bold", linespacing=1.5)

ax_heat.set_xticks(range(3))
ax_heat.set_xticklabels(dataset_labels, fontsize=8.5, linespacing=1.3)
ax_heat.set_yticks(range(len(model_labels)))
ax_heat.set_yticklabels(model_labels, fontsize=10)
ax_heat.axvline(0.5, color="white", linewidth=3.0, zorder=3)
ax_heat.set_title(
    "Cross-domain generalisation: all models trained on Fake Papers only,\n"
    "evaluated zero-shot on PAN 2025 (arXiv) and PlagBench",
    fontsize=10, fontweight="bold", pad=10, color=C_NAVY,
)

# ── PAN obfuscation line chart ────────────────────────────────────────────────
obf_order  = ["simple", "medium", "hard"]
obf_labels = ["Simple", "Medium", "Hard"]
x_pos      = np.arange(len(obf_order))

# Use distinct colors + line styles so all 4 models are visible on white bg
OBF_COLOR = {
    "ModernBERT":   C_NAVY,
    "DeBERTa-v3":   C_BLUE,
    "BERT-base":    C_ORANGE,
    "BioBERT":      "#2EAA7B",
}
OBF_LS = {
    "ModernBERT":   "-",
    "DeBERTa-v3":   "-",
    "BERT-base":    "--",
    "BioBERT":      "--",
}
OBF_MK = {
    "ModernBERT":   "o",
    "DeBERTa-v3":   "o",
    "BERT-base":    "s",
    "BioBERT":      "s",
}

for row in xds_rows:
    obf_f1 = [
        row["pan_by_obf"].get(lvl, {}).get("f1_macro", np.nan)
        for lvl in obf_order
    ]
    c  = OBF_COLOR.get(row["label"], row["color"])
    ls = OBF_LS.get(row["label"], "-")
    mk = OBF_MK.get(row["label"], "o")
    ax_obf.plot(x_pos, obf_f1, color=c, marker=mk, linestyle=ls,
                markersize=8, linewidth=2.2, label=row["label"],
                markeredgecolor="white", markeredgewidth=1.0)

ax_obf.set_xticks(x_pos)
ax_obf.set_xticklabels(obf_labels, fontsize=10)
ax_obf.set_ylabel("Macro-F1 on PAN 2025", fontsize=10)
ax_obf.set_xlim(-0.35, len(obf_order) - 0.55)
ax_obf.set_ylim(0.84, 1.01)
ax_obf.yaxis.grid(True, color="#E8ECF0", linewidth=0.6, zorder=0)
ax_obf.set_axisbelow(True)
ax_obf.legend(
    handles=[
        plt.Line2D([0], [0], color=OBF_COLOR.get(r["label"], r["color"]),
                   lw=2, linestyle=OBF_LS.get(r["label"], "-"),
                   marker=OBF_MK.get(r["label"], "o"),
                   markersize=6, markeredgecolor="white", label=r["label"])
        for r in xds_rows
    ],
    loc="lower left", fontsize=9, frameon=True,
    framealpha=0.95, edgecolor=C_LGRAY,
)
ax_obf.set_title(
    "PAN 2025: F1 by obfuscation difficulty\n"
    "(zero-shot — threshold fixed from Fake Papers val set)",
    fontsize=10, fontweight="bold", pad=10, color=C_NAVY,
)

plt.savefig(OUT / "fig_cross_dataset_heatmap.png", bbox_inches="tight")
plt.close()
print("Saved fig_cross_dataset_heatmap.png")

print("\nAll figures saved to docs/figures/")
