# Stage 3 — BERT-base cross-encoder (lower bound)
# Single canonical config: lr=2e-5, bs=32 (Devlin et al. 2019 §A.3)
# BERT-base is the lower bound in the controlled progression; no LR screen needed.
#
# Original run note: epoch 3 OOM'd on T4 (16 GB). load_best_model_at_end=True
# recovered epoch-2 checkpoint (val_loss 0.0618 < epoch-1 0.0623). Epoch 3 is
# wrapped in try/except so the script completes gracefully if OOM recurs.
# Eval uses stage3_eval_universal.py after training.

import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.40", "datasets>=2.18", "accelerate>=0.27",
    "scikit-learn>=1.4", "polars>=1.0", "-q"])

import os, json
import numpy as np
import polars as pl
import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding,
)
from datasets import Dataset
from sklearn.metrics import f1_score, average_precision_score

TRAIN_PATH = "/dbfs/FileStore/thesis/data/stage3/train.parquet"
VAL_PATH   = "/dbfs/FileStore/thesis/data/stage3/val.parquet"
OUT_DIR    = "/dbfs/FileStore/thesis/models/stage3"
MODEL_NAME = "bert-base-uncased"
LR         = 2e-5
BS         = 32
EPOCHS     = 3
SEED       = 42
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}  |  lr={LR}  bs={BS}  epochs={EPOCHS}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

torch.manual_seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

train_df = pl.read_parquet(TRAIN_PATH)
val_df   = pl.read_parquet(VAL_PATH)

# T5-3B 3x oversampling (matches RoBERTa/DeBERTa/ModernBERT scripts)
t5_pos   = train_df.filter((pl.col("llm_label") == "t5_3b") & (pl.col("label") == 1))
train_df = pl.concat([train_df, t5_pos, t5_pos]).sample(fraction=1.0, shuffle=True, seed=SEED)

n_pos = int(train_df["label"].sum())
n_neg = len(train_df) - n_pos
w_pos = n_neg / n_pos
print(f"Train: {len(train_df):,}  pos={n_pos:,}  w_pos={w_pos:.3f}")
print(f"Val:   {len(val_df):,}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def make_dataset(df):
    ds = Dataset.from_dict({
        "text_a": df["query_text"].to_list(),
        "text_b": df["source_text"].to_list(),
        "label":  df["label"].cast(pl.Int32).to_list(),
    })
    def tok(b):
        return tokenizer(b["text_a"], b["text_b"],
                         truncation=True, max_length=512, padding=False)
    return ds.map(tok, batched=True, remove_columns=["text_a", "text_b"])

train_ds = make_dataset(train_df)
val_ds   = make_dataset(val_df)
collator = DataCollatorWithPadding(tokenizer)
w_tensor = torch.tensor([1.0, w_pos], dtype=torch.float)

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels,
            weight=w_tensor.to(outputs.logits.device),
        )
        return (loss, outputs) if return_outputs else loss

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

args = TrainingArguments(
    output_dir=os.path.join(OUT_DIR, "bert-base-run"),
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BS,
    per_device_eval_batch_size=BS,       # conservative: bs not bs*2, avoids eval OOM
    learning_rate=LR,
    warmup_ratio=0.1,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    seed=SEED,
    report_to="none",
    fp16=(DEVICE == "cuda"),
    dataloader_num_workers=0,
)

trainer = WeightedTrainer(
    model=model, args=args,
    train_dataset=train_ds, eval_dataset=val_ds,
    data_collator=collator,
)

oom_epoch = None
try:
    trainer.train()
    epochs_trained = EPOCHS
except torch.cuda.OutOfMemoryError:
    # Epoch 3 OOM'd in the original run on T4 (16 GB).
    # load_best_model_at_end=True will recover the best saved checkpoint.
    state = trainer.state
    oom_epoch = int(state.epoch) + 1 if state else EPOCHS
    epochs_trained = oom_epoch - 1
    print(f"OOM on epoch {oom_epoch} — using best checkpoint from epoch {epochs_trained}")
    torch.cuda.empty_cache()
    trainer._load_best_model()

# Val evaluation with threshold tuning
out    = trainer.predict(val_ds)
probs  = torch.softmax(torch.tensor(out.predictions), dim=-1)[:, 1].numpy()
labels = np.array(val_df["label"].to_list())

best_t, best_f1 = 0.5, 0.0
for t in np.arange(0.1, 0.9, 0.01):
    f1 = f1_score(labels, (probs >= t).astype(int), average="macro", zero_division=0)
    if f1 > best_f1:
        best_f1, best_t = f1, float(t)
pr_auc = average_precision_score(labels, probs)

print(f"\n=== BERT-base results ===")
print(f"Epochs trained: {epochs_trained}  (OOM epoch: {oom_epoch})")
print(f"Val F1:    {best_f1:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")
print(f"Threshold: {best_t:.2f}")

trainer.save_model(os.path.join(OUT_DIR, "bert-base-best"))
tokenizer.save_pretrained(os.path.join(OUT_DIR, "bert-base-best"))

# Collect per-epoch val losses from trainer log history
epoch_val_losses = {
    str(int(entry["epoch"])): round(entry["eval_loss"], 6)
    for entry in trainer.state.log_history
    if "eval_loss" in entry and "epoch" in entry
}

results = {
    "model":            MODEL_NAME,
    "checkpoint":       os.path.join(OUT_DIR, "bert-base-best"),
    "epochs_trained":   epochs_trained,
    "oom_epoch":        oom_epoch,
    "epoch_val_losses": epoch_val_losses,
    "val": {
        "f1_macro":  round(best_f1, 4),
        "pr_auc":    round(pr_auc, 4),
        "threshold": round(best_t, 2),
    },
}
with open(os.path.join(OUT_DIR, "bert-base-results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"Done. Run stage3_eval_universal.py for test metrics.")
