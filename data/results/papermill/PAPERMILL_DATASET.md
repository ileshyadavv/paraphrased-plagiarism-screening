# PaperMill Dataset — File Reference

The PaperMill dataset is a gold-standard evaluation set built from a publisher ethics
investigation into a biology paper-mill network. 16 confirmed (suspicious, source)
plagiarism pairs were resolved from the investigation; 110 hard negatives were constructed
to form a 126-pair evaluation set.

## Document-Level Evaluation Dataset

| File | Pairs | Description |
|------|-------|-------------|
| `papermill/stage1_eval_all_pairs.parquet` | **126** | **Complete PaperMill eval set.** 16 confirmed positive pairs + 110 constructed negatives (11 easy, 64 medium, 35 hard). Contains Stage 1 bibliographic features (jaccard, containment, overlap, etc.) for ALL pairs. **Use this for any document-level evaluation.** |
| `papermill/stage1_neg_containment.parquet` | 110 | Negative pairs only, with containment scores. Subset of the above. |

### Positive pairs breakdown
- **16 total** confirmed plagiarism doc pairs
- **9 of 16** have full text available (scored by Stage 4)
- **7 of 16** lack usable full text → Stage 4 blind; semantic score set to 0
- Saved containment scores for the 7 text-missing positives (`complementarity.text_missing_positives` in `papermill_stage4_full_eval.json`): 0.241, 0.336, 0.750, 0.248, 0.173, 0.072, 0.047. All 7 pass the proposed 0.04 pre-filter; only 4 exceed the illustrative 0.22 screening threshold.

### Negative construction (3 tiers, `scripts/data/papermill_neg_containment.py`)
- Candidates: papers from the mill papers' journals within ±2 years. Each negative pairs a mill paper with a candidate.
- Tiers are assigned by containment only (not by subject labels):
  - **35 hard**: sampling window containment ∈ [0.10, 0.40]; observed range 0.10–0.27
  - **64 medium**: 0 < containment < 0.10
  - **11 easy**: containment = 0
- Because the hard tier is banded by containment, comparisons between containment and Jaccard on this set are confounded.

## Stage 4 Excerpt Scores

Per-excerpt ModernBERT scores are stored locally (downloaded from DBFS after GPU job):

| File | Description |
|------|-------------|
| `papermill/papermill_stage4_excerpt_scores.parquet` | Per-excerpt MB scores for all (plag, src) pairs where plag full text is available. 85,280 excerpts across 9 unique suspicious EIDs. |

## Stage 4 Document-Level Results

| File | Pairs | Description |
|------|-------|-------------|
| `papermill/papermill_stage4_full_eval.json` | **126** | System-level eval — all pairs; text-missing positives scored 0. |
| `papermill/papermill_stage4_text_only_eval.json` | **96** | Model-quality eval — only pairs where suspicious paper has full text. |
| `papermill/papermill_fulltexts_coverage.json` | — | Coverage log from the full-text fetch job (not distributed). |

## Key Metrics (126 pairs, 16 pos)

Two kinds of F1 appear in this project and should not be mixed:
- **Grid-selected F1** (`best_f1` in `papermill_stage4_full_eval.json`): best macro-F1 over thresholds 0.05–0.95 in steps of 0.05. This is a restricted sweep, not an exhaustive optimum.
- **Illustrative operating points** (τ = 0.22 for containment, τ = 0.16 for fusion): chosen by hand on the evaluation set. Because these thresholds are not on the 0.05 grid, their F1 can exceed the grid-selected value.

### Full system-level eval (126 pairs; text-missing pairs get semantic score 0)
| Strategy | PR-AUC | CI₉₅ | Grid-selected macro-F1 |
|----------|--------|------|------------------------|
| Stage 1 containment | 0.792 | [0.595, 0.943] | 0.864 |
| Stage 4 max | 0.588 | [0.354, 0.810] | 0.813 |
| Stage 4 top-10 | 0.605 | [0.379, 0.816] | 0.829 |
| **Fusion top-10 + S1 (α=0.3)** | **0.856** | [0.686, 0.987] | **0.908** |

### Illustrative operating points (provenance note)
| Operating point | TP | FN | FP | TN | Macro-F1 |
|-----------------|----|----|----|----|----------|
| Containment, τ=0.22 | 11 | 5 | 1 | 109 | 0.880 |
| Fusion top-10 + S1 (α=0.3), τ=0.16 | 13 | 3 | 1 | 109 | 0.924 |

- The containment row is computed in `scripts/evaluation/local/plot_confusion_matrices.py` from `stage1_eval_all_pairs.parquet` (not distributed).
- The fusion row is **hard-coded** in that script; the computation that produced it is not in this repository. Partial corroboration from saved files: (i) the 4 text-missing positives with containment ≥ 0.229 (= 0.16 / 0.7) are exactly the 4 listed above, and the 3 remaining misses are text-missing, as reported; (ii) in `papermill_stage4_text_only_eval.json`, fusion (α=0.3) reaches positive-class F1 0.947 at τ=0.138 on the 96 text-available pairs, i.e. 9/9 positives with one false positive at that threshold. Full verification needs the excerpt-score parquet.
- `fusion_rescue` in `papermill_stage4_full_eval.json` is a different analysis (max pooling, τ=0.15) and should not be compared with the table above.

### Text-available eval (96 pairs, 9 positives)
| Strategy | PR-AUC | CI₉₅ | Best positive-class F1 (200-step grid, 0.01–0.99) |
|----------|--------|------|-------------------------------------|
| Stage 1 alone | 0.829 | [0.547, 1.000] | 0.824 |
| Stage 4 max | 0.947 | [0.794, 1.000] | 0.947 |
| Stage 4 top-10 | **0.977** | [0.888, 1.000] | 0.947 |
| Fusion top-10 + S1 (α=0.3) | 0.963 | [0.836, 1.000] | 0.947 |

With full text available, Stage 4 top-10 alone (0.977) ranks above fusion (0.963). The text-available pairs are not a random subset (most missing positives are retracted or tombstoned), so the full-vs-text gap is not a controlled effect of missing text.

## Eval Scripts (local — run from repo root)

```bash
python scripts/evaluation/local/stage4_papermill_full_eval.py   # system-level (126 pairs)
python scripts/evaluation/local/stage4_papermill_text_only_eval.py  # model-quality (96 pairs)
```

Both read from `data/results/papermill/papermill_stage4_excerpt_scores.parquet`, which is not distributed.
