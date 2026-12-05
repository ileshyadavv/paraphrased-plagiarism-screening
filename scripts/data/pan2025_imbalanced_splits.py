"""
Create stratified 80/10/10 partition of PAN 2025 val pairs for the
class-imbalance ablation experiment.

Experiment design:
  Hypothesis: LLM underperformance at 9.9% prevalence is due to prior
  miscalibration, not task difficulty. Fine-tuning with class weights corrects
  the prior; the model still learns the same paraphrase signal.

  Three training conditions (all from the 80% pool):
    A. Balanced (50% prevalence)  — 150K pairs (75,000 pos + 75,000 neg)
    B. Imbalanced, no weights     — 150K pairs (14,850 pos + 135,150 neg, 9.9%)
    C. Imbalanced + class weights — same data as B, weights applied at training time

  All three tested cross-domain on Fake Papers test set.
  LLM inference uses 20K pairs from the 10% held-out split at 9.9%.

Outputs (data/results/stage3/):
  pan_imb_train_balanced.parquet         — 150K, 50% prev  (condition A)
  pan_imb_train_imbalanced.parquet       — 150K, 9.9% prev (conditions B + C)
  pan_imb_val.parquet                    — 44,740 pairs, natural ~50% (early stopping)
  pan_imb_llm_eval.parquet               — 20K pairs, 9.9% (LLM inference test)

Run: python scripts/data/pan2025_imbalanced_splits.py
"""

import numpy as np
import polars as pl
from pathlib import Path

PAN_PATH    = "data/results/stage3/pan2025_val_pairs.parquet"
OUT_DIR     = Path("data/results/stage3")

# Prevalence matching Fake Papers test set
FP_PREV     = 0.099   # 9.9%

# Split fractions (document-level would be better but pair-level is fine here
# since the experiment is about prevalence, not document leakage)
TRAIN_FRAC  = 0.80
VAL_FRAC    = 0.10
LLM_FRAC    = 0.10   # held-out for LLM inference (not used in ModernBERT training)

# Training set sizes
N_TRAIN     = 150_000   # pairs per training condition
N_TRAIN_POS_IMBALANCED = int(N_TRAIN * FP_PREV)   # 14,850
N_TRAIN_NEG_IMBALANCED = N_TRAIN - N_TRAIN_POS_IMBALANCED  # 135,150
N_TRAIN_POS_BALANCED   = N_TRAIN // 2             # 75,000
N_TRAIN_NEG_BALANCED   = N_TRAIN // 2             # 75,000

# LLM eval set size
N_LLM       = 20_000
N_LLM_POS   = int(N_LLM * FP_PREV)   # 1,980
N_LLM_NEG   = N_LLM - N_LLM_POS      # 18,020

SEED        = 2024


def stratified_split_by_obfuscation(df_label, n, seed):
    """Sample n rows from df_label, stratified by obfuscation column."""
    if "obfuscation" not in df_label.columns:
        return df_label.sample(n=min(n, len(df_label)), seed=seed, shuffle=True)
    counts = df_label.group_by("obfuscation").len().sort("obfuscation").to_dicts()
    total  = len(df_label)
    parts, alloc = [], 0
    for i, row in enumerate(counts):
        n_obf = (n - alloc) if i == len(counts) - 1 else round(n * row["len"] / total)
        n_obf = min(n_obf, row["len"])
        parts.append(
            df_label.filter(pl.col("obfuscation") == row["obfuscation"])
                    .sample(n=n_obf, seed=seed, shuffle=True)
        )
        alloc += n_obf
    return pl.concat(parts).sample(fraction=1.0, shuffle=True, seed=seed)


def main():
    print("Loading PAN 2025 val pairs...")
    df = pl.read_parquet(PAN_PATH)
    print(f"  Total: {len(df):,}  pos={df.filter(pl.col('label')==1).shape[0]:,}  "
          f"neg={df.filter(pl.col('label')==0).shape[0]:,}")

    pos_all = df.filter(pl.col("label") == 1).sample(fraction=1.0, shuffle=True, seed=SEED)
    neg_all = df.filter(pl.col("label") == 0).sample(fraction=1.0, shuffle=True, seed=SEED)
    N_POS, N_NEG = len(pos_all), len(neg_all)

    # 80 / 10 / 10 splits on pos and neg separately (maintains prevalence within each split)
    pos_train = pos_all[:int(N_POS * TRAIN_FRAC)]
    pos_val   = pos_all[int(N_POS * TRAIN_FRAC): int(N_POS * (TRAIN_FRAC + VAL_FRAC))]
    pos_llm   = pos_all[int(N_POS * (TRAIN_FRAC + VAL_FRAC)):]

    neg_train = neg_all[:int(N_NEG * TRAIN_FRAC)]
    neg_val   = neg_all[int(N_NEG * TRAIN_FRAC): int(N_NEG * (TRAIN_FRAC + VAL_FRAC))]
    neg_llm   = neg_all[int(N_NEG * (TRAIN_FRAC + VAL_FRAC)):]

    print(f"\n80% training pool:  {len(pos_train):,} pos  {len(neg_train):,} neg")
    print(f"10% val pool:       {len(pos_val):,} pos  {len(neg_val):,} neg")
    print(f"10% LLM eval pool:  {len(pos_llm):,} pos  {len(neg_llm):,} neg")

    # ── Condition A: Balanced training (50% prevalence) ──────────────────────
    assert N_TRAIN_POS_BALANCED <= len(pos_train), "Not enough positives for balanced train"
    assert N_TRAIN_NEG_BALANCED <= len(neg_train), "Not enough negatives for balanced train"
    train_balanced = pl.concat([
        stratified_split_by_obfuscation(pos_train, N_TRAIN_POS_BALANCED, SEED),
        neg_train.sample(n=N_TRAIN_NEG_BALANCED, seed=SEED, shuffle=True),
    ]).sample(fraction=1.0, shuffle=True, seed=SEED)

    # ── Condition B/C: Imbalanced training (9.9% prevalence) ─────────────────
    assert N_TRAIN_POS_IMBALANCED <= len(pos_train), "Not enough positives for imbalanced train"
    assert N_TRAIN_NEG_IMBALANCED <= len(neg_train), "Not enough negatives for imbalanced train"
    train_imbalanced = pl.concat([
        stratified_split_by_obfuscation(pos_train, N_TRAIN_POS_IMBALANCED, SEED),
        neg_train.sample(n=N_TRAIN_NEG_IMBALANCED, seed=SEED, shuffle=True),
    ]).sample(fraction=1.0, shuffle=True, seed=SEED)

    # ── Validation split (for early stopping, natural ~50%) ──────────────────
    pan_val = pl.concat([pos_val, neg_val]).sample(fraction=1.0, shuffle=True, seed=SEED)

    # ── LLM eval split (9.9% prevalence, held-out) ───────────────────────────
    assert N_LLM_POS <= len(pos_llm), "Not enough positives for LLM eval"
    assert N_LLM_NEG <= len(neg_llm), "Not enough negatives for LLM eval"
    llm_eval = pl.concat([
        stratified_split_by_obfuscation(pos_llm, N_LLM_POS, SEED),
        neg_llm.sample(n=N_LLM_NEG, seed=SEED, shuffle=True),
    ]).sample(fraction=1.0, shuffle=True, seed=SEED)

    # ── Save ─────────────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in [
        ("pan_imb_train_balanced",   train_balanced),
        ("pan_imb_train_imbalanced", train_imbalanced),
        ("pan_imb_val",              pan_val),
        ("pan_imb_llm_eval",         llm_eval),
    ]:
        path = OUT_DIR / f"{name}.parquet"
        split.write_parquet(path)
        n_p = split.filter(pl.col("label") == 1).shape[0]
        prev = n_p / len(split)
        print(f"  Saved {name}.parquet: {len(split):,} pairs  pos={n_p:,}  prevalence={prev:.1%}")

    print("\nClass weights for Condition C (imbalanced + weights):")
    w_pos = (1 - FP_PREV) / FP_PREV
    print(f"  w_pos = {w_pos:.2f}  w_neg = 1.0  (ratio = {w_pos:.1f}:1)")
    print(f"  Same as Fake Papers training: w_pos = 9.1")


if __name__ == "__main__":
    main()
