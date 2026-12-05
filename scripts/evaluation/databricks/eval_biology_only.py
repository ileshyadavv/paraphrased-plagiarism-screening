"""
H3.2 Biology-Only Evaluation — runs BERT-base and BioBERT on biology/biomedical
test pairs only to properly test the DAPT hypothesis.

Supervisor feedback: H3.2 was tested on all Fake Papers (mixed domains).
BioBERT's advantage should appear on biology papers specifically; it likely
hurts on non-biology papers, cancelling out globally. This script isolates
the biology subset for a fair H3.2 test.

Biology ASJC codes (1000-series = Life Sciences + selected 3000-series):
  1300 = Biochemistry, Genetics and Molecular Biology
  1100 = Agricultural and Biological Sciences
  2400 = Immunology and Microbiology
  2700 = Medicine (general)
  1900 = Earth and Planetary Sciences (excluded)

Outputs:
  /dbfs/FileStore/thesis/models/stage3/h3b_biology_only_results.json
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.49,<5.0", "scikit-learn>=1.4", "polars>=1.0", "-q"])

import json, os
import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import average_precision_score, f1_score
from sklearn.utils import resample

# Biology/biomedical ASJC abbreviations (BibDB stores as strings, not numeric codes)
# BioBERT trained on PubMed/PMC — relevant domains:
BIO_ASJC_CODES = {
    "MEDI",  # Medicine
    "BIOC",  # Biochemistry, Genetics and Molecular Biology
    "AGRI",  # Agricultural and Biological Sciences
    "PHAR",  # Pharmacology, Toxicology and Pharmaceutics
    "NEUR",  # Neuroscience
    "IMMU",  # Immunology and Microbiology (may appear as IMMU or BIOC subfield)
    "NURS",  # Nursing
    "DENT",  # Dentistry
}

TEST_PATH   = "/dbfs/FileStore/thesis/data/stage3/test.parquet"
SUBS_PATH   = "/dbfs/FileStore/thesis/data/test_subjareas.parquet"
OUT_PATH    = "/dbfs/FileStore/thesis/models/stage3/h3b_biology_only_results.json"
BATCH_SIZE  = 32
MAX_LENGTH  = 512
N_BOOT      = 2000
SEED        = 42
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "bert-base":  ("/dbfs/FileStore/thesis/models/stage3/bert-base-best",  0.79),
    "biobert":    ("/dbfs/FileStore/thesis/models/stage3/biobert-best",    0.14),
    "modernbert": ("/dbfs/FileStore/thesis/models/stage3/modernbert-best", 0.17),
}

os.makedirs("/dbfs/FileStore/thesis/models/stage3", exist_ok=True)
print(f"Device: {DEVICE}")

# ── 1. Identify biology EIDs ──────────────────────────────────────────────────
print("Loading subject areas...")
subs = pl.read_parquet(SUBS_PATH)
print(f"Total test EIDs with metadata: {len(subs)}")

# Filter biology EIDs
bio_eids = set()
for row in subs.iter_rows(named=True):
    subj = row.get("subjareas") if row.get("subjareas") is not None else []
    # subjareas stored as string abbreviations (MEDI, BIOC, etc.)
    if any(str(s) in BIO_ASJC_CODES for s in subj):
        bio_eids.add(int(row["Eid"]))

all_eids = {int(row["Eid"]) for row in subs.iter_rows(named=True)}
non_bio_eids = all_eids - bio_eids
print(f"Biology EIDs: {len(bio_eids)} / {len(subs)}")
print(f"Non-biology EIDs: {len(non_bio_eids)} / {len(subs)}")

# ── 2. Load and split test set ────────────────────────────────────────────────
test = pl.read_parquet(TEST_PATH)
bio_test     = test.filter(pl.col("eid").is_in(list(bio_eids)))
nonbio_test  = test.filter(pl.col("eid").is_in(list(non_bio_eids)))
print(f"\nBiology-only test pairs:     {len(bio_test):,}  pos={int((bio_test['label']==1).sum()):,}")
print(f"Non-biology test pairs:      {len(nonbio_test):,}  pos={int((nonbio_test['label']==1).sum()):,}")

# Run on biology subset (primary H3.2 retest)
texts_q = bio_test["query_text"].to_list()
texts_s = bio_test["source_text"].to_list()
labels  = bio_test["label"].to_numpy()

# Also prepare non-biology for contrast
nonbio_q = nonbio_test["query_text"].to_list()
nonbio_s = nonbio_test["source_text"].to_list()
nonbio_l = nonbio_test["label"].to_numpy()


def run_inference(ckpt_dir, threshold, model_key):
    print(f"\n--- {model_key} (threshold={threshold}) ---")
    tok   = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        ckpt_dir, attn_implementation="eager").eval().to(DEVICE)

    probs = []
    for i in range(0, len(texts_q), BATCH_SIZE):
        enc = tok(texts_q[i:i+BATCH_SIZE], texts_s[i:i+BATCH_SIZE],
                  truncation=True, max_length=MAX_LENGTH,
                  padding=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, dim=-1)[:,1].cpu().numpy()
        probs.extend(p.tolist())
        if (i // BATCH_SIZE) % 50 == 0:
            print(f"  {i+BATCH_SIZE}/{len(texts_q)}")

    probs = np.array(probs)
    pr_auc = float(average_precision_score(labels, probs))
    preds  = (probs >= threshold).astype(int)
    f1    = float(f1_score(labels, preds, average="macro", zero_division=0))

    # Bootstrap CI
    rng = np.random.default_rng(SEED)
    boot_aucs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(labels), size=len(labels))
        if labels[idx].sum() == 0: continue
        boot_aucs.append(average_precision_score(labels[idx], probs[idx]))
    ci = [round(float(np.percentile(boot_aucs, 2.5)), 4),
          round(float(np.percentile(boot_aucs, 97.5)), 4)]

    print(f"  F1={f1:.4f}  PR-AUC={pr_auc:.4f}  CI95={ci}")
    del model
    torch.cuda.empty_cache()
    return {"f1_macro": round(f1,4), "pr_auc": round(pr_auc,4),
            "pr_auc_ci95": ci, "threshold": threshold,
            "n_pairs": len(labels), "n_pos": int(labels.sum())}


# ── Run on biology subset ────────────────────────────────────────────────────
print("\n=== BIOLOGY-ONLY (primary H3.2 retest) ===")
results_bio = {}
for key, (ckpt, thresh) in MODELS.items():
    results_bio[key] = run_inference(ckpt, thresh, key)

# ── Run on non-biology subset (contrast) ─────────────────────────────────────
print("\n=== NON-BIOLOGY (contrast) ===")
texts_q, texts_s, labels = nonbio_q, nonbio_s, nonbio_l
results_nonbio = {}
for key, (ckpt, thresh) in MODELS.items():
    results_nonbio[key] = run_inference(ckpt, thresh, key)

# Summary
print("\n=== H3.2 DOMAIN SPLIT SUMMARY ===")
print(f"{'Model':<14} {'Bio F1':>8}  {'Bio PRAUC':>10}  {'NoBio F1':>9}  {'NoBio PRAUC':>12}")
for k in MODELS:
    b = results_bio[k]; n = results_nonbio[k]
    print(f"{k:<14} {b['f1_macro']:.4f}    {b['pr_auc']:.4f}    "
          f"{n['f1_macro']:.4f}    {n['pr_auc']:.4f}")

with open(OUT_PATH, "w") as f:
    json.dump({
        "n_bio_eids":    len(bio_eids),
        "n_nonbio_eids": len(non_bio_eids),
        "n_bio_pairs":   len(bio_test),
        "n_nonbio_pairs": len(nonbio_test),
        "biology_results":    results_bio,
        "non_biology_results": results_nonbio,
        "note": ("H3.2 domain split: biology vs non-biology test pairs. "
                 "Supervisor feedback: DAPT benefit should appear on biology-domain pairs "
                 "specifically; global test mixes both and masks the effect.")
    }, f, indent=2)
print(f"\nSaved -> {OUT_PATH}")
