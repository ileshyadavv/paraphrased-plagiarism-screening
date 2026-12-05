
# Stage 3 — ModernBERT-base: successive halving HP search
# Matches stage3_train_roberta.py / stage3_train_deberta.py exactly except:
#   - Manual PyTorch training loop: HuggingFace Trainer incompatible on this
#     cluster due to DeepSpeed + accelerate version conflicts with transformers>=4.49
#   - attn_implementation="sdpa": FA2 requires Ampere (cc>=8.0); T4 is Turing cc7.5
#   - transformers>=4.49 required: fixes ModernBertUnpaddedRotaryEmbedding SDPA
#     incompatibility (position_ids TypeError, PRs #35901/#35344)
#   - fp32 only (USE_FP16=False): fp16 NaN persists on T4 even with GradScaler
#   - EVAL_BS=8 (NOT 32): fp32 attention matrices at EVAL_BS=32 = 8.8GB → OOM/NaN
#     (inf/inf in softmax); at EVAL_BS=8 = 2.2GB — within T4's 16GB
#   - No gradient_checkpointing_enable(): conflicts with ModernBERT's unpadded
#     SDPA, producing NaN on every batch from first forward pass (v17 finding)
#   - TRAIN_BS=8, GRAD_ACCUM=4: same effective batch=32; smaller bs for fp32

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

MODEL_NAME    = "answerdotai/ModernBERT-base"
TRAIN_PATH    = "/dbfs/FileStore/thesis/data/stage3/train.parquet"
VAL_PATH      = "/dbfs/FileStore/thesis/data/stage3/val.parquet"
OUT_DIR       = "/dbfs/FileStore/thesis/models/stage3"
TRAIN_BS      = 8
GRAD_ACCUM    = 4          # effective batch = 32
EVAL_BS       = 8          # 32 → OOM/NaN (inf/inf in fp32 softmax); 8 is safe
MAX_LEN       = 512  # SDPA produces NaN at all lengths on T4 (99% at 512, 42% at 256).
                     # eager attention: 0 NaN at 512 — fixes the issue completely.
                     # Root cause: SDPA unpadded kernel + ModernBERT alternating attention
                     # produces degenerate attention masks for some positions in fp32 on T4.
SEED          = 42
WARMUP_RATIO  = 0.1
LR_CANDIDATES = [5e-6, 1e-5, 3e-5]
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16      = False      # fp16 NaN on T4; fp32 stable at EVAL_BS=8

print(f"Device: {DEVICE} | fp32 | Model: {MODEL_NAME}")
print(f"effective_bs={TRAIN_BS*GRAD_ACCUM} | EVAL_BS={EVAL_BS} | LR candidates: {LR_CANDIDATES}")
torch.manual_seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

train_df = pl.read_parquet(TRAIN_PATH)
val_df   = pl.read_parquet(VAL_PATH)

t5_pos   = train_df.filter((pl.col("llm_label") == "t5_3b") & (pl.col("label") == 1))
train_df = pl.concat([train_df, t5_pos, t5_pos]).sample(fraction=1.0, shuffle=True, seed=SEED)
n_pos = int(train_df["label"].sum()); n_neg = len(train_df) - n_pos
w_pos = n_neg / n_pos
print(f"Train: {len(train_df):,}  w_pos={w_pos:.3f}")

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


val_loader  = make_loader(val_df, shuffle=False, batch_size=EVAL_BS)
val_labels  = np.array(val_df["label"].to_list())
w_tensor    = torch.tensor([1.0, w_pos], dtype=torch.float32).to(DEVICE)


def predict_val(model):
    model.eval()
    probs = []
    nan_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits.float()
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                # Replace NaN/Inf batch with maximum-uncertainty prediction (0.5)
                nan_batches += 1
                probs.extend([0.5] * logits.shape[0])
            else:
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                probs.extend(p)
    if nan_batches:
        print(f"  WARNING: {nan_batches} NaN/Inf batches replaced with p=0.5")
    probs = np.array(probs)
    if np.isnan(probs).any():
        print(f"  WARNING: {np.isnan(probs).sum()} NaN probs remain — returning F1=0")
        return 0.5, 0.0, 0.0
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        f1 = f1_score(val_labels, (probs >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1: best_f1, best_t = f1, float(t)
    return best_t, best_f1, float(average_precision_score(val_labels, probs))


def run_train(lr, num_epochs, output_dir):
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, attn_implementation="eager")
    # eager (not sdpa): SDPA produces NaN in 99% of val batches at seq_len=512 on T4.
    # eager produces 0 NaN at 512. Diagnostic (2026-05-18) confirmed:
    # sdpa NaN rate: 99% at 512, 89% at 384, 42% at 256. eager: 0% at all lengths.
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
                           output_dir=f"{OUT_DIR}/modernbert-screen-lr{lr}")
    screen_results.append({"lr": lr, "f1": round(f1,4),
                            "pr_auc": round(pr,4), "threshold": round(t,2)})
    print(f"  1-epoch val F1={f1:.4f}  PR-AUC={pr:.4f}")

print("\n=== LR screen summary ===")
for m in sorted(screen_results, key=lambda x: -x["f1"]):
    print(f"  lr={m['lr']:>8}  F1={m['f1']:.4f}  PR-AUC={m['pr_auc']:.4f}")

best_lr = max(screen_results, key=lambda x: x["f1"])["lr"]
print(f"\nBest LR: {best_lr}")

# ── Phase 2: full 3-epoch training ───────────────────────────────────────────
print(f"\n=== PHASE 2: full 3-epoch training with lr={best_lr} ===")
best_t, best_f1, best_pr = run_train(
    best_lr, num_epochs=3, output_dir=f"{OUT_DIR}/modernbert-best")
tokenizer.save_pretrained(f"{OUT_DIR}/modernbert-best")

print(f"\n=== ModernBERT-base FINAL ===")
print(f"Best LR: {best_lr}")
print(f"Val F1={best_f1:.4f}  PR-AUC={best_pr:.4f}  threshold={best_t:.2f}")

results = {
    "model": MODEL_NAME, "lr_screen": screen_results, "best_lr": best_lr,
    "val": {"f1": round(best_f1,4), "pr_auc": round(best_pr,4),
            "threshold": round(best_t,2), "lr": best_lr},
}
with open(f"{OUT_DIR}/modernbert-results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Done.")
