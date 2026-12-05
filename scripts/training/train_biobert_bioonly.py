"""
Stage 3 — BERT-base fine-tuned on biology-domain Fake Papers only.

This is the THIRD AXIS of the domain ablation:
  Axis 1: Pre-training domain   — BERT-base vs BioBERT vs SciBERT (same cross-domain fine-tuning)
  Axis 2: Architecture          — BERT → RoBERTa → DeBERTa → ModernBERT (same data)
  Axis 3: Fine-tuning data domain — BERT-base on ALL Fake Papers vs BIOLOGY-ONLY Fake Papers

Biology ASJC codes (BibDB):
  BIOC — Biochemistry, Genetics and Molecular Biology  (7.4% of Fake Papers)
  AGRI — Agricultural and Biological Sciences           (6.9%)
  MEDI — Medicine                                       (13.0%)
  IMMU — Immunology and Microbiology                    (included if present)

Motivation: PaperMill corpus = confirmed paper-mill biology papers. If fine-tuning on
domain-matched data helps, biology-only training should outperform cross-domain on
PaperMill. If cross-domain still wins, it demonstrates data quantity > domain match,
consistent with the Gururangan 2020 DAPT finding.

Key design: val and test splits are IDENTICAL to all other Stage 3 models so that
results are directly comparable. Only the training data is filtered.

Expected: ~200-270 biology EIDs → ~20-25K training pairs (vs 95K cross-domain).
"""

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
from pyspark.sql import SparkSession

MODEL_NAME = "dmis-lab/biobert-v1.1"
TRAIN_PATH = "/dbfs/FileStore/thesis/data/stage3/train.parquet"
VAL_PATH   = "/dbfs/FileStore/thesis/data/stage3/val.parquet"
OUT_DIR    = "/dbfs/FileStore/thesis/models/stage3"
TRAIN_BS   = 16
GRAD_ACCUM = 2
EVAL_BS    = 8
SEED       = 42
LR         = 1e-5   # from BioBERT cross-domain screen result
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# Biology ASJC codes to include
BIOLOGY_CODES = {"BIOC", "AGRI", "MEDI", "IMMU", "NEUR", "ENVI"}

print(f"Device: {DEVICE} | Model: {MODEL_NAME}")
print(f"Biology ASJC codes: {BIOLOGY_CODES}")

torch.manual_seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)

# ── Step 1: Get biology EIDs from Fake Papers metadata ──────────────────────
print("\nFetching Fake Papers subject areas from Databricks table...")
spark = SparkSession.builder.getOrCreate()

META_TABLE = "<fake-papers-metadata-table>"
meta_df = spark.table(META_TABLE).select("eid", "subjareas").toPandas()

bio_eids = set()
for _, row in meta_df.iterrows():
    areas = row["subjareas"] if row["subjareas"] is not None else []
    if any(code in BIOLOGY_CODES for code in areas):
        bio_eids.add(int(row["eid"]))

print(f"Biology papers found: {len(bio_eids)} / {len(meta_df)}")

# ── Step 2: Load and filter training data ───────────────────────────────────
print("\nLoading and filtering training data...")
train_full = pl.read_parquet(TRAIN_PATH)
val_df     = pl.read_parquet(VAL_PATH)

train_df = train_full.filter(pl.col("eid").is_in(bio_eids))
print(f"Full train:       {len(train_full):,} pairs  ({train_full['eid'].n_unique()} docs)")
print(f"Biology train:    {len(train_df):,} pairs  ({train_df['eid'].n_unique()} docs)")
print(f"Biology fraction: {len(train_df)/len(train_full)*100:.1f}%")

# T5-3B 3x oversampling (same as all other models)
t5_pos   = train_df.filter((pl.col("llm_label") == "t5_3b") & (pl.col("label") == 1))
train_df = pl.concat([train_df, t5_pos, t5_pos]).sample(fraction=1.0, shuffle=True, seed=SEED)

n_pos = int(train_df["label"].sum())
n_neg = len(train_df) - n_pos
w_pos = n_neg / n_pos
print(f"After T5 oversample: {len(train_df):,}  pos={n_pos:,}  w_pos={w_pos:.3f}")

# ── Step 3: Tokenise ─────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def make_ds(df):
    ds = Dataset.from_dict({
        "text_a": df["query_text"].to_list(),
        "text_b": df["source_text"].to_list(),
        "label":  df["label"].cast(pl.Int32).to_list(),
    })
    return ds.map(
        lambda b: tokenizer(b["text_a"], b["text_b"],
            truncation=True, max_length=512, padding=False),
        batched=True, remove_columns=["text_a", "text_b"],
    )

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

# ── Step 4: Train ────────────────────────────────────────────────────────────
print(f"\n=== Training BERT-base on biology-only data (lr={LR}) ===")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
args  = TrainingArguments(
    output_dir=f"{OUT_DIR}/biobert-bioonly-run",
    num_train_epochs=3,
    per_device_train_batch_size=TRAIN_BS,
    gradient_accumulation_steps=GRAD_ACCUM,
    per_device_eval_batch_size=EVAL_BS,
    learning_rate=LR,
    warmup_ratio=0.1,
    eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=(DEVICE == "cuda"),
    seed=SEED, report_to="none", dataloader_num_workers=0,
)
trainer = WeightedTrainer(model=model, args=args,
    train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator)
trainer.train()

# ── Step 5: Val evaluation ───────────────────────────────────────────────────
out   = trainer.predict(val_ds)
probs = torch.softmax(torch.tensor(out.predictions), dim=-1)[:, 1].numpy()
best_t, best_f1 = 0.5, 0.0
for t in np.arange(0.1, 0.9, 0.01):
    f1 = f1_score(val_labels, (probs >= t).astype(int), average="macro", zero_division=0)
    if f1 > best_f1: best_f1, best_t = f1, float(t)
pr_auc = average_precision_score(val_labels, probs)
val_metrics = {"f1": round(best_f1, 4), "pr_auc": round(pr_auc, 4),
               "threshold": round(best_t, 2), "lr": LR}

trainer.save_model(f"{OUT_DIR}/biobert-bioonly-best")
tokenizer.save_pretrained(f"{OUT_DIR}/biobert-bioonly-best")

del model, trainer
gc.collect()
torch.cuda.empty_cache()

print(f"\n=== BERT-base biology-only FINAL ===")
print(f"Val F1={val_metrics['f1']:.4f}  PR-AUC={val_metrics['pr_auc']:.4f}  threshold={val_metrics['threshold']:.2f}")

results = {
    "model": MODEL_NAME,
    "experiment": "biology-domain fine-tuning (axis 3 ablation)",
    "biology_codes": sorted(BIOLOGY_CODES),
    "n_bio_docs": len(bio_eids),
    "n_train_pairs": len(train_df),
    "n_full_train_pairs": len(train_full),
    "lr": LR,
    "val": val_metrics,
    "note": (
        "BioBERT fine-tuned on biology-domain Fake Papers only "
        f"(ASJC: {sorted(BIOLOGY_CODES)}, {len(bio_eids)} docs, {len(train_df):,} pairs). "
        "Val/test splits identical to cross-domain runs for direct comparison. "
        "Answers: does domain-matched fine-tuning data help, independent of pre-training?"
    ),
}
with open(f"{OUT_DIR}/biobert-bioonly-results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved -> {OUT_DIR}/biobert-bioonly-results.json")
print("Done.")
