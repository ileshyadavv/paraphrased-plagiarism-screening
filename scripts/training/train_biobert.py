
# Stage 3 — BioBERT-base: successive halving HP search
# Domain-specific pretraining ablation: same BERT architecture as bert-base-uncased
# but pre-trained on PubMed + PMC full text (Lee et al. 2020).
# Answers supervisor question: does biomedical-domain pretraining help
# on the PaperMill corpus (predominantly biology papers)?
# Hypothesis (Gururangan et al. 2020): gain should be modest (~0.5-1% F1)
# with 95K fine-tuning pairs — DAPT benefits diminish at large fine-tuning scale.

import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.40", "datasets>=2.18", "accelerate>=0.27",
    "scikit-learn>=1.4", "polars>=1.0", "-q"])

import os, gc, json
import numpy as np
import polars as pl
import torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding)
from datasets import Dataset
from sklearn.metrics import f1_score, average_precision_score

MODEL_NAME    = "dmis-lab/biobert-v1.1"
TRAIN_PATH    = "/dbfs/FileStore/thesis/data/stage3/train.parquet"
VAL_PATH      = "/dbfs/FileStore/thesis/data/stage3/val.parquet"
OUT_DIR       = "/dbfs/FileStore/thesis/models/stage3"
TRAIN_BS      = 16
GRAD_ACCUM    = 2
EVAL_BS       = 8
SEED          = 42
LR_CANDIDATES = [1e-5, 2e-5, 5e-5]   # same range as BERT-base for fair comparison
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | Model: {MODEL_NAME} | effective_bs={TRAIN_BS*GRAD_ACCUM}")
print(f"LR candidates: {LR_CANDIDATES}")

torch.manual_seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

train_df = pl.read_parquet(TRAIN_PATH)
val_df   = pl.read_parquet(VAL_PATH)

t5_pos   = train_df.filter((pl.col("llm_label")=="t5_3b") & (pl.col("label")==1))
train_df = pl.concat([train_df, t5_pos, t5_pos]).sample(fraction=1.0, shuffle=True, seed=SEED)
n_pos = int(train_df["label"].sum()); n_neg = len(train_df) - n_pos
w_pos = n_neg / n_pos
print(f"Train: {len(train_df):,}  w_pos={w_pos:.3f}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def make_ds(df):
    ds = Dataset.from_dict({
        "text_a": df["query_text"].to_list(),
        "text_b": df["source_text"].to_list(),
        "label":  df["label"].cast(pl.Int32).to_list(),
    })
    return ds.map(lambda b: tokenizer(b["text_a"], b["text_b"],
        truncation=True, max_length=512, padding=False),
        batched=True, remove_columns=["text_a","text_b"])

train_ds   = make_ds(train_df)
val_ds     = make_ds(val_df)
collator   = DataCollatorWithPadding(tokenizer)
w_tensor   = torch.tensor([1.0, w_pos], dtype=torch.float)
val_labels = np.array(val_df["label"].to_list())

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out    = model(**inputs)
        loss   = torch.nn.functional.cross_entropy(
            out.logits, labels, weight=w_tensor.to(out.logits.device))
        return (loss, out) if return_outputs else loss

def run_train(lr, num_epochs, output_dir):
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    args  = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=TRAIN_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        per_device_eval_batch_size=EVAL_BS,
        learning_rate=lr,
        warmup_ratio=0.1,
        eval_strategy="epoch", save_strategy="no" if num_epochs==1 else "epoch",
        load_best_model_at_end=(num_epochs>1),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=(DEVICE=="cuda"),
        seed=SEED, report_to="none", dataloader_num_workers=0,
    )
    trainer = WeightedTrainer(model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator)
    trainer.train()
    out   = trainer.predict(val_ds)
    probs = torch.softmax(torch.tensor(out.predictions), dim=-1)[:,1].numpy()
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        f1 = f1_score(val_labels, (probs>=t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1: best_f1, best_t = f1, float(t)
    pr_auc = average_precision_score(val_labels, probs)
    metrics = {"f1": round(best_f1,4), "pr_auc": round(pr_auc,4),
               "threshold": round(best_t,2), "lr": lr}
    if num_epochs == 1:
        # free GPU memory between screen runs
        del model, out
        trainer.model = None
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
        return None, metrics
    return trainer, metrics

# ── Phase 1: 1-epoch LR screen ─────────────────────────────────
print("\n=== PHASE 1: 1-epoch LR screen ===")
screen_results = []
for lr in LR_CANDIDATES:
    print(f"\n--- lr={lr} ---")
    _, metrics = run_train(lr, num_epochs=1,
        output_dir=f"{OUT_DIR}/biobert-screen-lr{lr}")
    screen_results.append(metrics)
    print(f"  1-epoch val F1={metrics['f1']:.4f}  PR-AUC={metrics['pr_auc']:.4f}")

print("\n=== LR screen summary ===")
for m in sorted(screen_results, key=lambda x: -x["f1"]):
    print(f"  lr={m['lr']:>8}  F1={m['f1']:.4f}  PR-AUC={m['pr_auc']:.4f}")

best_lr = max(screen_results, key=lambda x: x["f1"])["lr"]
print(f"\nBest LR: {best_lr}")

# ── Phase 2: full 3-epoch training ─────────────────────────────
print(f"\n=== PHASE 2: full 3-epoch training with lr={best_lr} ===")
trainer, val_metrics = run_train(
    best_lr, num_epochs=3, output_dir=f"{OUT_DIR}/biobert-best-run")

trainer.save_model(f"{OUT_DIR}/biobert-best")
tokenizer.save_pretrained(f"{OUT_DIR}/biobert-best")

print(f"\n=== BioBERT-base FINAL ===")
print(f"Best LR: {best_lr}")
print(f"Val F1={val_metrics['f1']:.4f}  PR-AUC={val_metrics['pr_auc']:.4f}  threshold={val_metrics['threshold']:.2f}")

results = {
    "model": MODEL_NAME, "lr_screen": screen_results,
    "best_lr": best_lr, "val": val_metrics,
}
with open(f"{OUT_DIR}/biobert-results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Done.")
