# Reproducibility and Scalability Notes

This document separates three kinds of statement: **measured** results (backed by a file in `data/results/`), **theoretical** complexity, and **projections** for a deployment that has not been built or measured.

---

## 1. Environment

| Item | Status |
|---|---|
| Python version | `.python-version` (3.11) |
| Dependencies | Declared in `pyproject.toml` (`uv sync`). No lockfile is included, so exact versions are not pinned. |
| Credentials | `.env.example` lists the required variables; values are placeholders. |
| GPU / cluster code | `scripts/training/` and `scripts/evaluation/databricks/` target the publisher's internal Databricks cluster and are not runnable as-is elsewhere. |
| Licence | No licence file is included in this anonymised copy. |

---

## 2. Data availability

| Dataset | Access | In this repo |
|---|---|---|
| Fake Papers (synthetic training/eval corpus) | Restricted (publisher) | Aggregate result JSONs only |
| PaperMill (16 confirmed pairs + 110 negatives) | Internal (publisher ethics investigation) | Aggregate result JSONs only; no article identifiers |
| PAN 2025 | Public ([Zenodo 14969012](https://zenodo.org/records/14969012)) | 50-document spot-check sample |
| PlagBench | Public | 1,080-pair evaluation CSV |

Intermediate parquet files (training pairs, excerpt scores, Stage 1 pair tables) and model checkpoints are not distributed. Notebook outputs were cleared for anonymisation. Consequently:

- **Reproducible from this repo alone:** reading the aggregate JSONs; checking metrics that are stored there.
- **Reproducible with public data + GPU:** Stage 2 retrieval on PAN 2025 and Stage 3 inference on PAN/PlagBench, *if* a checkpoint is retrained (checkpoints are not distributed).
- **Not reproducible externally:** Stage 3 training on Fake Papers and all PaperMill analyses.

Training-pair counts: `stage3_training_pairs.parquet` holds 120,405 pairs before filtering. `pipeline/stage3/split.py` removes identical-text positives, queries under 20 characters, conflicting labels and exact duplicates, leaving 120,332 (95,744 / 12,248 / 12,340).

---

## 3. Per-stage complexity (theoretical)

Per candidate document pair, for fixed model width; *m*, *n* = suspect and source paragraphs (or chunks), *T* = tokens per unit, *k* = retrieval depth (5).

| Stage | Complexity | Implementation status |
|---|---|---|
| 1 Bibliographic overlap | O(\|R_A\| + \|R_B\|) | Implemented for evaluated pairs. An inverted reference index for candidate generation is **proposed, not implemented**. |
| 2 Dense retrieval | O((m+n)·T²) encoding + O(m·n) similarity | Implemented (exact search). Runs on CPU or GPU; the PAN runs were submitted as GPU cluster jobs. |
| 3 Cross-encoder | O(m·k·T²) | Implemented (ModernBERT-base, 149M). |
| 4 Aggregation + fusion | O(m·k) | Implemented. |

**Cascade:** using Stage 1 as a gate before Stages 2–4 is a **proposed deployment design**. It was not run as a cascade; all evaluated pairs were scored by all stages where evidence was available.

---

## 4. Measured results relevant to scalability

| Quantity | Value | Source |
|---|---|---|
| Containment gate at 0.04 on the PaperMill set | prunes about half of the 110 negatives; all 16 positives retained | Thesis analysis; holds for one mill network only |
| Cross-document retrieval R@5 (PAN, 50K queries) | 0.873 | `stage2/pan2025_stage2_results.json` |
| End-to-end PAN PR-AUC (2,000 doc pairs) | 0.879 (top-3 and top-5 tied at 3 d.p.) | `stage4/pan2025_e2e_v2_results.json` |
| Stage 3 passage-level PR-AUC on PAN gold pairs | 0.991 | `stage3/cross_dataset_pan2025_modernbert-base.json` |

The 0.991 figure is a passage-level score on all 447,400 PAN gold pairs, not a document-level oracle on the 2,000-pair sample. The difference from 0.879 is therefore **suggestive** of retrieval loss, not a controlled measurement of it.

---

## 5. Projections (not measured)

- **Pruning at corpus scale.** Most document pairs in a large corpus are expected to share no references, so a Stage 1 gate should prune far more than the ~50% observed on the 126-pair benchmark. No corpus-scale pruning rate has been measured.
- **Inference cost.** No per-pair latency or throughput benchmark is included in this repository. Earlier drafts quoted ~44 ms/pair and publisher-scale run times; those figures have no supporting artefact here and have been removed.
- **Distillation.** Distilling the cross-encoder to a bi-encoder could reduce Stage 3 cost; this has not been implemented or measured.
- **Local vs API cost.** A locally hosted cross-encoder incurs compute cost rather than per-call API charges; the actual cost difference has not been measured.

---

## 6. Interpretation cautions

- **LLM vs fine-tuned gap.** The ~11-point macro-F1 gap on the imbalanced synthetic set largely disappears on balanced PAN 2025, but the benchmarks also differ in domain, negative construction and paraphrasers. The change cannot be attributed to prevalence or calibration alone.
- **Pooling depth.** Top-10 pooling was selected on the sparse PaperMill set; top-3/top-5 tie on PAN. Pooling depth should be re-tuned for new document types.
- **Calibration.** Top-k pooling ranks best on PAN but has Brier scores (0.32–0.46) worse than an all-negative predictor (0.108); softmax and mean pooling are much better calibrated. ECE uses 5 bins on PaperMill and 10 bins on PAN, so ECE values are not comparable across the two.
- **Bootstrap.** CIs use 2,000 resamples for PaperMill and the synthetic test set and 1,000 for PAN end-to-end (seed 42). Some documents recur across pairs, so pairs are only approximately independent.
