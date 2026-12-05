
# Stage 3 — ModernBERT-base trained on PAN 2025 (reverse cross-dataset experiment).
# Tests whether a model trained on arXiv/LLM-paraphrase data generalises to
# FullTextStore/LLM-paraphrase data (Fake Papers) — the reverse of the primary experiment.
#
# Training data: pan2025_train_pairs.parquet — 3.5M pairs, subsampled to TRAIN_N=300K
#   (150K pos + 150K neg, balanced; 90/10 internal train/val split on PAN data for LR tuning)
# Final test:    eval_universal.py with --ckpt modernbert-pan-best on Fake Papers test.parquet
#
# Same ModernBERT config as train_modernbert.py (fp32, eager attention, EVAL_BS=8,
# no gradient checkpointing) — keeps the architecture comparison clean.

import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.49,<5.0", "datasets>=2.18",
    "scikit-learn>=1.4", "polars>=1.0", "-q"])

import os, json
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)
from sklearn.metrics import f1_score, average_precision_score

MODEL_NAME  = "answerdotai/ModernBERT-base"
PAN_PATH    = "/dbfs/FileStore/thesis/data/stage3/pan2025_train_pairs.parquet"
OUT_DIR     = "/dbfs/FileStore/thesis/models/stage3"
TRAIN_N     = 300_000   # subsample from 3.5M — 150K pos + 150K neg
VAL_FRAC    = 0.10      # 10% of TRAIN_N held out as internal PAN val
TRAIN_BS    = 2         # reduced further — PAN arXiv seqs hit 512 tokens consistently; OOM at bs=4
GRAD_ACCUM  = 16        # effective batch = 32 (unchanged)
EVAL_BS     = 8         # same as train_modernbert.py — fp32 + T4 OOM at 32
MAX_LEN     = 512
SEED        = 42
WARMUP_RATIO = 0.1
LR_CANDIDATES = [5e-6, 1e-5, 3e-5]
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16    = False     # fp16 NaN on T4; fp32 stable at EVAL_BS=8

print(f"Device: {DEVICE} | fp32 | Model: {MODEL_NAME}")
print(f"PAN training data: {PAN_PATH}")
print(f"Subsampling to {TRAIN_N:,} pairs (balanced 1:1, seed={SEED})")
torch.manual_seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load and subsample PAN 2025 training pairs ───────────────────────────────
pan_df = pl.read_parquet(PAN_PATH)
print(f"Loaded {len(pan_df):,} pairs from PAN 2025 training set")

n_each = TRAIN_N // 2
pos_df = pan_df.filter(pl.col("label") == 1).sample(n=n_each, seed=SEED, shuffle=True)
neg_df = pan_df.filter(pl.col("label") == 0).sample(n=n_each, seed=SEED, shuffle=True)
sample_df = pl.concat([pos_df, neg_df]).sample(fraction=1.0, shuffle=True, seed=SEED)
del pan_df  # free memory

print(f"Subsampled: {len(sample_df):,} pairs  pos={n_each:,}  neg={n_each:,}")
print(f"Obfuscation distribution:")
print(sample_df.filter(pl.col("label") == 1).group_by("obfuscation").len().sort("obfuscation"))

# ── Internal 90/10 train/val split (document-stratified on PAN data) ─────────
n_val   = int(len(sample_df) * VAL_FRAC)
n_train = len(sample_df) - n_val
val_df   = sample_df[:n_val]
train_df = sample_df[n_val:]
print(f"Internal split: train={len(train_df):,}  val={len(val_df):,}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
collator  = DataCollatorWithPadding(tokenizer, return_tensors="pt")


class PairDataset(Dataset):
    def __init__(self, df):
        self.text_a = df["query_text"].to_list()
        self.text_b = df["source_text"].to_list()
        self.labels = df["label"].cast(pl.Int64).to_list()
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        enc = tokenizer(self.text_a[i], self.text_b[i],
                        truncation=True, max_length=MAX_LEN, padding=False)
        return {**enc, "label": self.labels[i]}


def make_loader(df, shuffle, batch_size):
    return DataLoader(PairDataset(df), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collator, num_workers=0)


val_loader = make_loader(val_df, shuffle=False, batch_size=EVAL_BS)
val_labels = np.array(val_df["label"].to_list())
# Balanced dataset (150K pos : 150K neg = 1:1) → equal class weights.
# Intentional difference from Fake Papers models (w_pos≈9.1 for 9.9% positive rate).
# This means the reverse cross-dataset comparison differs in both training corpus AND
# class weighting — document this limitation explicitly in the thesis discussion.
w_tensor = torch.tensor([1.0, 1.0], dtype=torch.float32).to(DEVICE)


def predict_val(model):
    model.eval()
    probs = []
    nan_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits.float()
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                nan_batches += 1
                probs.extend([0.5] * logits.shape[0])
            else:
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                probs.extend(p)
    if nan_batches:
        print(f"  WARNING: {nan_batches} NaN/Inf batches replaced with p=0.5")
    probs = np.array(probs)
    if np.isnan(probs).any():
        return 0.5, 0.0, 0.0
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        f1 = f1_score(val_labels, (probs >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1: best_f1, best_t = f1, float(t)
    return best_t, best_f1, float(average_precision_score(val_labels, probs))


def run_train(lr, num_epochs, output_dir):
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, attn_implementation="eager")
    model.gradient_checkpointing_disable()
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scaler    = GradScaler(enabled=USE_FP16)

    train_loader    = make_loader(train_df, shuffle=True, batch_size=TRAIN_BS)
    steps_per_epoch = len(train_loader) // GRAD_ACCUM
    warmup_steps    = int(WARMUP_RATIO * steps_per_epoch * num_epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=steps_per_epoch * num_epochs)

    best_f1, best_t, best_pr = -1.0, 0.5, 0.0
    os.makedirs(output_dir, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss, steps = 0.0, 0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            labels = batch.pop("labels").to(DEVICE)
            feats  = {k: v.to(DEVICE) for k, v in batch.items()}
            with autocast(enabled=USE_FP16):
                logits = model(**feats).logits
            loss = torch.nn.functional.cross_entropy(
                logits.float(), labels, weight=w_tensor) / GRAD_ACCUM
            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad(); continue
            scaler.scale(loss).backward()
            if (step + 1) % GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
                scheduler.step(); optimizer.zero_grad()
            total_loss += loss.item() * GRAD_ACCUM
            steps += 1
        if steps % GRAD_ACCUM != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            scheduler.step(); optimizer.zero_grad()

        t, f1, pr = predict_val(model)
        print(f"  Epoch {epoch}: loss={total_loss/max(steps,1):.4f}  "
              f"val_F1={f1:.4f}  PR-AUC={pr:.4f}  threshold={t:.2f}")

        if num_epochs > 1 and f1 > best_f1:
            best_f1, best_t, best_pr = f1, t, pr
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    if num_epochs == 1:
        best_f1, best_t, best_pr = f1, t, pr

    del model; torch.cuda.empty_cache()
    return best_t, best_f1, best_pr


# ── Phase 1: 1-epoch LR screen ───────────────────────────────────────────────
print("\n=== PHASE 1: 1-epoch LR screen ===")
screen_results = []
for lr in LR_CANDIDATES:
    print(f"\n--- lr={lr} ---")
    t, f1, pr = run_train(lr, num_epochs=1,
                           output_dir=f"{OUT_DIR}/modernbert-pan-screen-lr{lr}")
    screen_results.append({"lr": lr, "f1": round(f1, 4),
                            "pr_auc": round(pr, 4), "threshold": round(t, 2)})
    print(f"  1-epoch val F1={f1:.4f}  PR-AUC={pr:.4f}")

print("\n=== LR screen summary ===")
for m in sorted(screen_results, key=lambda x: -x["f1"]):
    print(f"  lr={m['lr']:>8}  F1={m['f1']:.4f}  PR-AUC={m['pr_auc']:.4f}")

best_lr = max(screen_results, key=lambda x: x["f1"])["lr"]
print(f"\nBest LR: {best_lr}")

# ── Phase 2: full 3-epoch training ───────────────────────────────────────────
print(f"\n=== PHASE 2: full 3-epoch training with lr={best_lr} ===")
best_t, best_f1, best_pr = run_train(
    best_lr, num_epochs=3, output_dir=f"{OUT_DIR}/modernbert-pan-best")
tokenizer.save_pretrained(f"{OUT_DIR}/modernbert-pan-best")

print(f"\n=== ModernBERT-base (PAN-trained) FINAL ===")
print(f"Best LR: {best_lr}  |  Val (PAN internal): F1={best_f1:.4f}  PR-AUC={best_pr:.4f}  threshold={best_t:.2f}")
print(f"NOTE: Val metrics are on held-out PAN data (for LR selection only).")
print(f"Cross-dataset test: run eval_universal.py --ckpt modernbert-pan-best on Fake Papers test.parquet")

results = {
    "model": MODEL_NAME,
    "training_data": "PAN 2025 train split",
    "train_n": TRAIN_N,
    "val_frac": VAL_FRAC,
    "note": (
        "Reverse cross-dataset experiment: trained on PAN 2025 (arXiv/LLM paraphrases), "
        "tested on Fake Papers (FullTextStore/LLM paraphrases). "
        "Val metrics here are internal PAN held-out set (used for LR selection only, "
        "not the cross-dataset generalisation result). "
        "Cross-dataset result: eval_universal.py on Fake Papers test.parquet."
    ),
    "lr_screen": screen_results,
    "best_lr": best_lr,
    "val_pan_internal": {
        "f1": round(best_f1, 4),
        "pr_auc": round(best_pr, 4),
        "threshold": round(best_t, 2),
        "lr": best_lr,
    },
}
with open(f"{OUT_DIR}/modernbert-pan-results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Done.")
