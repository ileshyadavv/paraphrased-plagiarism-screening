"""
Stage 3 — Cross-encoder fine-tuning for paraphrase classification.

Four architectures evaluated in a controlled progression, each isolating
one variable:
  1. BERT-base       — foundational lower bound (Devlin et al. 2019)
  2. RoBERTa-base    — pretraining quality, identical architecture (Liu et al. 2019)
  3. DeBERTa-v3-base — disentangled attention; SOTA on MRPC (He et al. 2023)
  4. ModernBERT-base — 8192-token context, 2-4x faster than DeBERTa (Warner et al. 2024)

Input format
------------
[CLS] query_text [SEP] source_text [SEP]
Binary classification: 1 = paraphrase, 0 = not paraphrase

Class imbalance
---------------
9.9% positive rate. Two mechanisms:
  1. Global inverse-frequency class weighting: CrossEntropyLoss(weight=[1.0, w_pos])
     where w_pos = n_neg / n_pos ≈ 9.1. Applied to all models.
  2. T5-3B positive oversampling (3x): T5-3B positive pairs are duplicated in the
     training set to partially compensate for the 2.3% Stage 2 retrieval miss rate
     (56 of 2,443 T5-3B paragraphs never appear as positives). Oversampling is
     mathematically equivalent to 3x per-sample upweighting for SGD and is more
     transparent than a custom loss weight. The 3x factor is conservative relative
     to the ~7x miss-rate ratio; its effectiveness is measured via per-LLM test F1.

Threshold selection
-------------------
Decision threshold tuned on validation set via F1 maximisation rather than
using the default 0.5 — the imbalanced class distribution shifts the optimal
threshold significantly below 0.5.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import polars as pl


MODELS = {
    "bert-base":       "bert-base-uncased",
    "roberta-base":    "roberta-base",
    "deberta-v3-base": "microsoft/deberta-v3-base",
    "modernbert-base": "answerdotai/ModernBERT-base",
}

# Canonical learning rates from each model's original paper.
# Using paper-recommended HPs rather than grid search — more defensible than
# an arbitrary grid and matches the experimental setup each architecture was
# validated on. Grid search (lr x batch) was infeasible on T4 GPU (~4 hrs/run).
#
#   BERT-base:       lr=2e-5, bs=32  (Devlin et al. 2019, Table 4)
#   RoBERTa-base:    lr=2e-5, bs=32  (Liu et al. 2019, §4)
#   DeBERTa-v3-base: lr=7e-6, bs=32  (He et al. 2023, Table 6, MRPC)
#   ModernBERT-base: lr=3e-5, bs=32  (Warner et al. 2024, BERT-convention fine-tuning)
CANONICAL_LR = {
    "bert-base":       2e-5,
    "roberta-base":    2e-5,
    "deberta-v3-base": 7e-6,
    "modernbert-base": 3e-5,
}

MAX_LENGTHS = {
    "bert-base":       [512],
    "roberta-base":    [512],
    "deberta-v3-base": [512, 1024],
    "modernbert-base": [512, 1024, 2048],
}


@dataclass
class TrainConfig:
    model_key:      str           # one of MODELS keys
    output_dir:     str
    train_path:     str
    val_path:       str
    learning_rates: list[float]   = field(default_factory=lambda: [1e-5, 2e-5, 5e-5])
    batch_sizes:    list[int]     = field(default_factory=lambda: [16, 32])
    num_epochs:     int           = 3
    seed:           int           = 42
    device:         str           = "cuda"


def _llm_class_weights(train_df: pl.DataFrame) -> dict[int, float]:
    """
    Compute global inverse-frequency class weights for CrossEntropyLoss.

    Returns {0: 1.0, 1: n_neg/n_pos} (~9.1 for the 9.9% positive rate).

    Note: per-LLM stratified weighting (e.g. a separate w_pos for T5-3B
    proportional to its 2.3% retrieval miss rate vs ~0.3% for other LLMs)
    was considered but replaced by 3x oversampling in run_training, which
    is mathematically equivalent for SGD and easier to reason about.
    If oversampling is found insufficient, per-LLM weights can be added here.
    """
    n_pos = train_df["label"].sum()
    n_neg = len(train_df) - n_pos
    return {0: 1.0, 1: n_neg / n_pos}


def _build_dataset(df: pl.DataFrame, tokenizer, max_length: int):
    """Build a HuggingFace Dataset from a polars DataFrame."""
    from datasets import Dataset

    records = {
        "text_a": df["query_text"].to_list(),
        "text_b": df["source_text"].to_list(),
        "label":  df["label"].cast(pl.Int32).to_list(),
    }
    ds = Dataset.from_dict(records)

    def tokenize(batch):
        return tokenizer(
            batch["text_a"],
            batch["text_b"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    return ds.map(tokenize, batched=True, remove_columns=["text_a", "text_b"])


def _f1_threshold(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return (best_threshold, best_f1) via grid search on validation set."""
    from sklearn.metrics import f1_score

    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        preds = (probs >= t).astype(int)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t  = float(t)
    return best_t, best_f1


def run_training(config: TrainConfig) -> dict:
    """
    Fine-tune a cross-encoder for paraphrase classification.

    Grid search over learning_rates x batch_sizes x max_lengths (model-specific).
    Within each run, the checkpoint with the best eval_loss is saved
    (load_best_model_at_end=True). The best HP combination is selected by
    threshold-optimised validation F1 across runs.

    Returns
    -------
    dict with best_config, best_val_f1, best_threshold, output_dir
    """
    import torch
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        TrainingArguments, Trainer, DataCollatorWithPadding,
    )
    from sklearn.metrics import f1_score, average_precision_score

    torch.manual_seed(config.seed)

    train_df = pl.read_parquet(config.train_path)
    val_df   = pl.read_parquet(config.val_path)

    # T5-3B 3× oversampling: miss rate 2.3% vs ~0.3% mean across other LLMs.
    # Concat two extra copies of T5-3B positives so the model sees them 3× per epoch.
    t5_pos   = train_df.filter((pl.col("llm_label") == "t5_3b") & (pl.col("label") == 1))
    train_df = (
        pl.concat([train_df, t5_pos, t5_pos])
        .sample(fraction=1.0, shuffle=True, seed=config.seed)
    )

    model_name  = MODELS[config.model_key]
    max_lengths = MAX_LENGTHS[config.model_key]
    class_weights = _llm_class_weights(train_df)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    collator  = DataCollatorWithPadding(tokenizer)

    best_val_f1   = -1.0
    best_config   = {}
    best_threshold = 0.5

    for max_len in max_lengths:
        train_ds = _build_dataset(train_df, tokenizer, max_len)
        val_ds   = _build_dataset(val_df,   tokenizer, max_len)

        for lr in config.learning_rates:
            for bs in config.batch_sizes:
                run_name = f"{config.model_key}_lr{lr}_bs{bs}_maxlen{max_len}"
                run_dir  = os.path.join(config.output_dir, run_name)

                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name, num_labels=2
                )

                w = torch.tensor(
                    [class_weights[0], class_weights[1]], dtype=torch.float
                ).to(config.device)

                class WeightedTrainer(Trainer):
                    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                        labels  = inputs.pop("labels")
                        outputs = model(**inputs)
                        logits  = outputs.logits
                        loss    = torch.nn.functional.cross_entropy(logits, labels, weight=w)
                        return (loss, outputs) if return_outputs else loss

                args = TrainingArguments(
                    output_dir              = run_dir,
                    num_train_epochs        = config.num_epochs,
                    per_device_train_batch_size = bs,
                    per_device_eval_batch_size  = bs * 2,
                    learning_rate           = lr,
                    eval_strategy           = "epoch",
                    save_strategy           = "epoch",
                    load_best_model_at_end  = True,
                    metric_for_best_model   = "eval_loss",
                    seed                    = config.seed,
                    report_to               = "none",
                    dataloader_num_workers  = 0,
                )

                trainer = WeightedTrainer(
                    model           = model,
                    args            = args,
                    train_dataset   = train_ds,
                    eval_dataset    = val_ds,
                    data_collator   = collator,
                )
                trainer.train()

                # Evaluate on val with threshold tuning
                preds_out = trainer.predict(val_ds)
                probs = torch.softmax(
                    torch.tensor(preds_out.predictions), dim=-1
                )[:, 1].numpy()
                labels = np.array(val_df["label"].to_list())

                threshold, val_f1 = _f1_threshold(probs, labels)
                pr_auc = average_precision_score(labels, probs)

                print(
                    f"{run_name}: val_F1={val_f1:.4f} "
                    f"threshold={threshold:.2f} PR-AUC={pr_auc:.4f}"
                )

                if val_f1 > best_val_f1:
                    best_val_f1    = val_f1
                    best_threshold = threshold
                    best_config    = {
                        "model":      config.model_key,
                        "model_name": model_name,
                        "lr":         lr,
                        "batch_size": bs,
                        "max_length": max_len,
                        "val_f1":     val_f1,
                        "val_pr_auc": pr_auc,
                        "threshold":  threshold,
                        "run_dir":    run_dir,
                    }

    print(f"\nBest config: {best_config}")
    return best_config
