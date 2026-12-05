"""
Stage 3 — Evaluation: excerpt-level paraphrase classification.

Metrics
-------
- F1 macro (overall)  : primary classification metric on full test set
- F1 macro (rank-1)   : same metric restricted to rank-1 retrieval pairs only
- PR-AUC              : prioritised over ROC-AUC given 9.9% positive rate
- Per-LLM F1          : stratified by paraphrasing model (T5-3B expected hardest)

Two-tier reporting design
-------------------------
The test set contains rank-1 through rank-5 negatives. Rank-1 negatives are the
hardest: their mean E5 cosine similarity (0.947) exceeds that of true positives
(0.916), so cosine-based retrieval would assign them the WRONG label. The overall
F1 is dominated by rank 2-5 negatives (88% of negatives), which inflates the
apparent performance.

Rank-1-only F1 is reported alongside overall F1 to isolate the genuinely hard
subset and demonstrate that the cross-encoder improves on retrieval similarity
where it matters most. Both metrics are reported in the thesis.

All metrics computed on the held-out test set (100 documents, never seen
during training or threshold selection).
"""

from __future__ import annotations

import json
import numpy as np
import polars as pl


def evaluate_model(
    model_dir:      str,
    test_path:      str,
    threshold:      float,
    output_path:    str,
    device:         str = "cpu",
    batch_size:     int = 64,
) -> dict:
    """
    Evaluate a fine-tuned cross-encoder on the held-out test set.

    Parameters
    ----------
    model_dir   : path to saved HuggingFace model checkpoint
    test_path   : path to test.parquet (from stage3/split.py)
    threshold   : decision threshold from validation F1 maximisation
    output_path : path to write JSON results
    device      : "cuda" for GPU, "cpu" for local verification

    Returns
    -------
    dict with overall and per-LLM metrics
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.metrics import f1_score, average_precision_score

    test_df = pl.read_parquet(test_path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    model.to(device)

    # Encode in batches
    all_probs = []
    texts_a = test_df["query_text"].to_list()
    texts_b = test_df["source_text"].to_list()

    for i in range(0, len(texts_a), batch_size):
        batch_a = texts_a[i : i + batch_size]
        batch_b = texts_b[i : i + batch_size]
        enc = tokenizer(
            batch_a, batch_b,
            truncation=True, max_length=512,
            padding=True, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        all_probs.extend(probs.tolist())

    probs  = np.array(all_probs)
    labels = test_df["label"].cast(pl.Int32).to_numpy()
    preds  = (probs >= threshold).astype(int)

    rank1_mask = (test_df["rank"] == 1).to_numpy()

    def _metrics(l, p, d):
        return {
            "f1_macro": f1_score(l, d, average="macro",  zero_division=0),
            "f1_pos":   f1_score(l, d, average="binary", zero_division=0),
            "pr_auc":   average_precision_score(l, p) if l.sum() > 0 else 0.0,
            "n_pairs":  int(len(l)),
            "n_pos":    int(l.sum()),
        }

    overall = {
        **_metrics(labels, probs, preds),
        "threshold": threshold,
    }

    # Rank-1-only subset: hardest negatives (cosine > positive mean)
    r1_idx = np.where(rank1_mask)[0]
    rank1 = {
        **_metrics(labels[r1_idx], probs[r1_idx], preds[r1_idx]),
        "threshold": threshold,
        "note": "rank-1 retrieval pairs only; negatives have higher cosine than positives",
    }

    # Per-LLM stratification (full test set)
    per_llm = {}
    for llm in test_df["llm_label"].unique().to_list():
        mask = test_df["llm_label"] == llm
        idx  = [i for i, m in enumerate(mask.to_list()) if m]
        if not idx:
            continue
        idx = np.array(idx)
        per_llm[llm] = _metrics(labels[idx], probs[idx], preds[idx])

    # Per-LLM on rank-1 only
    per_llm_rank1 = {}
    for llm in test_df["llm_label"].unique().to_list():
        mask = (test_df["llm_label"] == llm).to_numpy() & rank1_mask
        idx  = np.where(mask)[0]
        if not len(idx):
            continue
        per_llm_rank1[llm] = _metrics(labels[idx], probs[idx], preds[idx])

    results = {
        "overall":       overall,
        "rank1":         rank1,
        "per_llm":       per_llm,
        "per_llm_rank1": per_llm_rank1,
    }

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== Stage 3 Results: {model_dir} ===")
    print(f"  Overall F1:   {overall['f1_macro']:.4f}"
          f"  (n={overall['n_pairs']}, pos={overall['n_pos']})")
    print(f"  Rank-1 F1:    {rank1['f1_macro']:.4f}"
          f"  (n={rank1['n_pairs']}, pos={rank1['n_pos']}) -- hard subset")
    print(f"  PR-AUC:       {overall['pr_auc']:.4f}")
    print(f"  Threshold:    {overall['threshold']:.2f}")
    print(f"\n  Per-LLM F1 (overall → rank-1):")
    for llm in sorted(per_llm, key=lambda x: per_llm[x]["f1_macro"]):
        m   = per_llm[llm]
        m1  = per_llm_rank1.get(llm, {})
        r1f = m1.get("f1_macro", float("nan"))
        print(f"    {llm:<25} {m['f1_macro']:.4f} → {r1f:.4f}  n={m['n_pairs']}")
    print(f"\nSaved → {output_path}")

    return results
