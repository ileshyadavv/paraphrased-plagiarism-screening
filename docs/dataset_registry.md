# Dataset Registry

> Last updated: 2026-06-24 — complete inventory of the whole repo.

---

## Where everything lives

| Location | What's there |
|---|---|
| **GitHub repo** (`data/raw/`, `data/results/`) | Small inputs, final result files, public benchmark samples |
| **publisher S3** (`<restricted-s3-path>`) | Fake Papers raw dataset (restricted access) |
| **Databricks DBFS** (`dbfs:/FileStore/thesis/`) | Large processed outputs, model checkpoints, cross-dataset eval pairs |
| **Local only / gitignored** | Large intermediate files — see `.gitignore` |

---

## Datasets

### PaperMill (Gold Standard — Internal Publisher Dataset)

25 confirmed plagiarism cases from a publisher ethics investigation into a biology paper-mill network. 16 unique (plagiarist, source) EID pairs resolved via BibDB (100% coverage).

| File | Location | Purpose |
|---|---|---|
| `data/raw/papermill/papermill_plagiarism_full_list.xlsx` | GitHub | Raw input — 70 flagged papers from ethics investigation; source of ground-truth labels |
| `data/raw/papermill/papermill_with_eids.parquet` | GitHub | Paper metadata + BibDB EIDs for all 25 confirmed papers; entry point for pipeline |
| `data/raw/papermill/papermill_reference_lists.parquet` | GitHub | BibDB reference lists for all 25 papers (100% coverage); input to Stage 1 |
| `data/raw/papermill/papermill_full_texts.parquet` | GitHub | Full-text paragraphs for 21/25 papers from FullTextStore S3 snapshot; input to Stage 2/3 |
| `data/raw/papermill/papermill_ref_citation_counts.parquet` | GitHub | Citation counts for all referenced EIDs from BibDB; used in Stage 1 citation-count analysis |
| `data/raw/papermill/papermill_ref_pub_years.parquet` | Local only (gitignored) | Publication years for referenced EIDs — recomputable from BibDB |
| `data/raw/papermill/papermill_negative_pairs.parquet` | GitHub | Candidate negative pairs before containment filtering; input to Stage 1 scoring |
| `data/raw/papermill/papermill_neg_reference_lists.parquet` | GitHub | Reference lists for 493 negative candidate papers; used only by `fetch_papermill_s3.ipynb` |
| `data/raw/papermill/papermill_eval_pairs.parquet` | GitHub | (query, source) pairs assembled before Stage 1 scoring; output of `fetch_papermill_s3.ipynb` Section 4 |
| `data/piis_full_text_retrieval_all.txt` | Local only (gitignored — contains FullTextStore PIIs) | PIIs of all PaperMill papers for full-text retrieval from FullTextStore S3 |
| `data/piis_full_text_retrieval_neg.txt` | Local only (gitignored — contains FullTextStore PIIs) | PIIs of negative-pair papers for full-text retrieval |

**Full-text coverage:** 96/126 pairs have at least one side with full text. Missing EIDs logged in `papermill_fulltexts_coverage.json` (local only — contains internal EIDs).

**PaperMill pipeline results:** See `data/results/papermill/PAPERMILL_DATASET.md` for full inventory.

---

### Fake Papers (Training + Stage 3/4 Evaluation — Internal the publisher)

1,000 open-access FullTextStore articles paraphrased by 5 LLMs. **Not stored locally** — restricted access on publisher S3.

| File | Location | Purpose |
|---|---|---|
| Raw benchmark | `<restricted-s3-path>` | 24,382 paragraphs, binary + LLM labels — read via Databricks only |
| `data/results/stage3/train.parquet` | Local only (gitignored) | 95,744 pairs (800 docs, seed=42) — main cross-encoder training data |
| `data/results/stage3/val.parquet` | Local only (gitignored) | 12,248 pairs (100 docs) — used for early stopping and threshold selection |
| `data/results/stage3/test.parquet` | Local only (gitignored) | 12,340 pairs (100 docs) — held-out final evaluation |
| `data/results/stage3/test_labels.npy` | Local only | Binary test labels as numpy array; used by eval scripts |
| `data/results/stage3/modernbert_test_probs.npy` | Local only | ModernBERT predicted probabilities on test set; used for PR curve generation |
| `data/results/stage2/stage3_training_pairs.parquet` | Local only (gitignored) | 120,405 (query, source, label) pairs for Stage 2 E5 training |
| `data/results/stage2/hard_negatives.parquet` | Local only | 60,659 hard-negative triplets from E5 retrieval; for optional E5 fine-tuning |

---

### PAN 2025 (Cross-Dataset Generalisation — Stages 2, 3, 4)

arXiv preprints paraphrased by DeepSeek-R1, Llama-3, Mistral. Character-offset XML annotations at 3 obfuscation levels.

**Source:** [Zenodo 14969012](https://zenodo.org/records/14969012) · [Task overview](https://pan.webis.de/clef25/pan25-web/generated-plagiarism-detection.html)

| File | Location | Purpose |
|---|---|---|
| `data/raw/pan2025/00_spot_check/` | GitHub | 50 annotated doc pairs — used for early Stage 2 cross-document spot-check (R@5=0.307) |
| `data/raw/pan2025/00_spot_check_truth/` | GitHub | Character-offset XML truth files for spot-check pairs |
| `data/raw/pan2025/pan25-validation.zip` | Local only (gitignored, 321MB) | Full validation zip from Zenodo — unzipped to `02_validation/` |
| `data/raw/pan2025/01_train/` | Local only (gitignored) | PAN 2025 training set for reverse cross-dataset experiments |
| `data/raw/pan2025/README.md` | GitHub | PAN 2025 dataset notes and processing instructions |
| `data/results/stage3/pan2025_val_pairs.parquet` | Local only (gitignored) | 447,400 balanced excerpt pairs for Stage 3/4 eval (223,700 pos + 223,700 neg) |
| `data/results/stage3/pan2025_val_50k_stratified.parquet` | Local only | 50,000 stratified subsample (8334 simple + 8333 med + 8333 hard pos + 25K neg); used for LLM baselines |
| `data/results/stage3/pan2025_train_pairs.parquet` | Local only (gitignored) | 3,505,248 training pairs (1.75M pos + 1.75M neg) for reverse cross-dataset experiment |
| `data/results/stage3/pan2025_docs.parquet` | Local only | Document-level metadata for all 7,976 PAN 2025 doc pairs; used by e2e eval |
| `data/results/stage3/pan_imb_train_balanced.parquet` | Local only | Balanced PAN training split built by `pan2025_imbalanced_splits.py`; training not run |
| `data/results/stage3/pan_imb_train_imbalanced.parquet` | Local only | Imbalanced PAN training split (real-world 9.9% class ratio); training not run |
| `data/results/stage3/pan_imb_val.parquet` | Local only | Validation split for class-ratio ablation; experiment not run |
| `data/results/stage3/pan_imb_llm_eval.parquet` | Local only | Eval dataset (20K PAN pairs at 9.9% positive rate) for class-ratio ablation; **LLM inference not run** — `fig_llm_class_imbalance.png` uses hardcoded values from existing FP (9.9%) and PAN-oracle (50%) experiments |

---

### PlagBench (Stage 3 Multi-Type Stress Test)

1,080 evaluation pairs across verbatim/paraphrase/summary types.

**Source:** Lee et al. NAACL 2025 · [GitHub](https://github.com/Brit7777/plagbench)

| File | Location | Purpose |
|---|---|---|
| `data/raw/plagbench/plagbench_eval.csv` | GitHub | 1,080 eval pairs (public) — raw, label is "yes"/"no" string |
| `data/raw/plagbench/README.md` | GitHub | Schema, pipeline applicability notes, and obfuscation type breakdown |
| `data/results/stage3/plagbench_pairs.parquet` | Local only (gitignored) | Normalised eval-ready parquet (label → 0/1); generated by `parse_plagbench_data.ipynb` |

---

### Wahle 2021 / 2022

> **Status:** Excluded from pipeline — Wahle 2021 public release contains only paraphrased SPUN files (no source originals); Wahle 2022 has no paired structure. Neither adds meaningful signal for pairwise pipeline.

| File | Location | Purpose |
|---|---|---|
| `data/raw/wahle2021/MPC.zip` | Local only (gitignored, 2.2GB) | Downloaded but excluded — no paired source/plagiarism structure |
| `data/raw/wahle2022/wahle2022_train.parquet` | Local only (gitignored) | Downloaded but excluded — no paired structure |

---

## Pipeline Results Summary

### Stage 1 — Bibliographic Overlap

| File | Location | Purpose |
|---|---|---|
| `data/results/papermill/stage1_eval_all_pairs.parquet` | Local only (gitignored — plag_eid/src_eid columns contain internal EIDs) | Complete PaperMill eval: 126 pairs (16 pos + 110 neg), all 9 Stage 1 measures; primary Stage 1 result |
| `data/results/papermill/PAPERMILL_DATASET.md` | GitHub | Full inventory of PaperMill result files and annotation decisions |
| `data/results/stage1/fig_pr_auc_comparison.png` | GitHub | PR-AUC comparison across all 9 Stage 1 measures (Figure for RQ1 table) |
| `data/results/stage1/fig_discrimination_boxplot.png` | GitHub | Score distribution boxplots for positive vs negative pairs per measure |
| `data/results/stage1/fig_measure_comparison.png` | GitHub | Side-by-side measure comparison figure |
| `data/results/stage1/fig_robustness.png` | GitHub | Robustness analysis across tier-stratified negatives |

### Stage 2 — Dense Alignment (E5)

| File | Location | Purpose |
|---|---|---|
| `data/results/stage2/stage2_all_results.json` | GitHub | Full recall@k results across all alignment strategies (E5, TF-IDF, SBERT) on PaperMill |
| `data/results/stage2/stage2_tfidf_results.json` | GitHub | TF-IDF alignment recall@k results on PaperMill; used as lexical baseline comparison |
| `data/results/stage2/pan2025_stage2_results.json` | GitHub | PAN 2025 spot-check cross-document E5 results (R@5=0.307, 50 doc pairs) |
| `data/results/stage2/fig_stage2_retrieval.png` | GitHub | Stage 2 recall@k curves across strategies |
| `data/results/stage2/stage2_recall_at_k.png` | GitHub | Alternative recall@k figure used in thesis |
| `data/results/stage2/stage3_training_pairs.parquet` | Local only (gitignored) | 120,405 Stage 3 training pairs generated from Stage 2 alignment |
| `data/results/stage2/hard_negatives.parquet` | Local only | 60,659 hard-negative triplets for optional E5 fine-tuning |

### Stage 3 — Cross-Encoder Classification

#### In-distribution results (Fake Papers test set)

| File | Location | Purpose |
|---|---|---|
| `data/results/stage3/bert-base-results-v2.json` | GitHub | BERT-base: test F1=0.976, PR-AUC=0.987, Brier=0.0083 |
| `data/results/stage3/roberta-base-results-v2.json` | GitHub | RoBERTa-base: test F1=0.980, PR-AUC=0.993, Brier=0.0074 |
| `data/results/stage3/deberta-v3-base-results-v2.json` | GitHub | DeBERTa-v3-base: test F1=0.982, PR-AUC=0.994, Brier=0.0052 |
| `data/results/stage3/modernbert-base-results-v2.json` | GitHub | ModernBERT-base ✓ selected: test F1=0.982, PR-AUC=0.9944, Brier=0.0051, threshold=0.17 |
| `data/results/stage3/modernbert-pan-results-v2.json` | GitHub | PAN-trained ModernBERT evaluated on FP test set: cross-domain reverse transfer |
| `data/results/stage3/biobert-results-v2.json` | GitHub | BioBERT domain pre-training ablation: test F1 vs ModernBERT |
| `data/results/stage3/scibert-results-v2.json` | GitHub | SciBERT domain pre-training ablation |
| `data/results/stage3/bert-bioonly-results-v2.json` | GitHub | BERT fine-tuned on biology-only subset ablation |
| `data/results/stage3/biobert-bioonly-results-v2.json` | GitHub | BioBERT fine-tuned on biology-only subset ablation |
| `data/results/stage3/modernbert_test_probs.npy` | Local only | ModernBERT predicted probabilities on FP test set; input to PR curve scripts |
| `data/results/stage3/test_labels.npy` | Local only | Binary test labels; paired with `modernbert_test_probs.npy` |

#### LLM baselines — Fake Papers test set (12,340 pairs, 10.1% positive rate)

| File | Location | Purpose |
|---|---|---|
| `data/results/stage3/llm-fp-haiku-v1-zeroshot-results.json` | GitHub | Haiku v1 zero-shot on FP (structured prompt): F1=0.474 — baseline for prompt ablation |
| `data/results/stage3/llm-fp-haiku-v1-fewshot-results.json` | GitHub | Haiku v1 few-shot on FP (structured prompt): F1=0.474 — shows structured prompt collapses |
| `data/results/stage3/llm-fp-haiku-simple-zeroshot-results.json` | GitHub | Haiku simple zero-shot on FP: F1=0.724 |
| `data/results/stage3/llm-fp-haiku-simple-fewshot-results.json` | GitHub | Haiku simple few-shot on FP: F1=0.819 |
| `data/results/stage3/llm-fp-sonnet-v1-zeroshot-results.json` | GitHub | Sonnet v1 zero-shot on FP: F1=0.496 |
| `data/results/stage3/llm-fp-sonnet-simple-zeroshot-results.json` | GitHub | Sonnet simple zero-shot on FP: F1=0.732 |
| `data/results/stage3/llm-fp-sonnet-simple-fewshot-results.json` | GitHub | Sonnet simple few-shot on FP: F1=0.872 (best Claude on FP) |
| `data/results/stage3/llm-gpt54-simple-results.json` | Local (untracked) | GPT-5.4 zero-shot on FP: F1=0.693, PR-AUC=0.342 (real logprobs) |
| `data/results/stage3/llm-gpt54-fewshot-results.json` | Local (untracked) | GPT-5.4 few-shot on FP: F1=0.860, PR-AUC=0.736 (best LLM PR-AUC on FP) |
| `data/results/stage3/llm-gpt54mini-simple-results.json` | Local (untracked) | GPT-5.4-mini zero-shot on FP: F1=0.669, PR-AUC=0.283 |
| `data/results/stage3/llm-gpt54mini-fewshot-results.json` | Local (untracked) | GPT-5.4-mini few-shot on FP: F1=0.620, PR-AUC=0.458 |
| `.bak` variants of haiku/sonnet simple results | Local (untracked) | Backup snapshots before result file renames — safe to delete |

#### LLM baselines — PAN 2025 (excerpt-level, oracle pairs)

| File | Location | Purpose |
|---|---|---|
| `data/results/stage3/llm-pan-haiku-full-simple-zeroshot-results.json` | GitHub | Haiku simple zero-shot on full 447K PAN pairs: F1=0.968 |
| `data/results/stage3/llm-pan-haiku-full-simple-fewshot-results.json` | GitHub | Haiku simple few-shot on full 447K PAN pairs: F1=0.977 |
| `data/results/stage3/llm-pan-sonnet-50k-simple-zeroshot-results.json` | GitHub | Sonnet simple zero-shot on PAN 50K stratified subsample: F1=0.964 |
| `data/results/stage3/llm-pan-sonnet-50k-simple-fewshot-results.json` | GitHub | Sonnet simple few-shot on PAN 50K stratified subsample: F1=0.972 |
| `data/results/stage3/llm-pan-gpt54-50k-simple-zeroshot-results.json` | GitHub | GPT-5.4 zero-shot on PAN 50K subsample: F1=0.961, PR-AUC=0.980 (real logprobs) |
| `data/results/stage3/llm-pan-gpt54-50k-simple-fewshot-results.json` | Local (untracked) | GPT-5.4 few-shot on PAN 50K stratified subsample: F1=0.962, PR-AUC=0.977 |
| `data/results/stage3/llm-pan-gpt54mini-50k-simple-zeroshot-results.json` | Local (untracked) | GPT-5.4-mini zero-shot on PAN 50K stratified subsample: F1=0.942, PR-AUC=0.969 |
| `data/results/stage3/llm-pan-gpt54mini-50k-simple-fewshot-results.json` | Local (untracked) | GPT-5.4-mini few-shot on PAN 50K stratified subsample: F1=0.943, PR-AUC=0.968 |
| `data/results/stage3/llm-pan-gpt54-50k-simple-zeroshot-checkpoint.json` | Local only | Checkpoint for GPT-5.4 PAN zeroshot run; resumes interrupted API calls |

#### Cross-dataset generalisation results

| File | Location | Purpose |
|---|---|---|
| `data/results/stage3/cross_dataset_pan2025_modernbert-base.json` | GitHub | PAN 2025 cross-domain eval: FP-trained ModernBERT F1=0.973, PR-AUC=0.991 |
| `data/results/stage3/cross_dataset_pan2025_modernbert-pan-best.json` | Local (untracked) | PAN 2025 in-domain eval: PAN-trained ModernBERT F1=0.998, PR-AUC=1.000 (upper bound) |
| `data/results/stage3/cross_dataset_pan2025_deberta-v3-base.json` | GitHub | PAN 2025 cross-domain eval: DeBERTa F1=0.964, PR-AUC=0.994 |
| `data/results/stage3/cross_dataset_pan2025_bert-base.json` | GitHub | PAN 2025 cross-domain eval: BERT-base F1=0.943 |
| `data/results/stage3/cross_dataset_pan2025_biobert.json` | GitHub | PAN 2025 cross-domain eval: BioBERT F1=0.955 |
| `data/results/stage3/cross_dataset_plagbench_modernbert-base.json` | GitHub | PlagBench stress test: FP-trained ModernBERT across verbatim/paraphrase/summary |
| `data/results/stage3/cross_dataset_plagbench_deberta-v3-base.json` | GitHub | PlagBench stress test: DeBERTa cross-dataset |
| `data/results/stage3/cross_dataset_plagbench_bert-base.json` | GitHub | PlagBench stress test: BERT-base cross-dataset |
| `data/results/stage3/cross_dataset_plagbench_biobert.json` | GitHub | PlagBench stress test: BioBERT cross-dataset |

#### Stage 3 figures

| File | Location | Purpose |
|---|---|---|
| `data/results/stage3/fig_cm_fp_indomain.png` | GitHub | Confusion matrices: all models on FP test set (in-domain) |
| `data/results/stage3/fig_cm_rq34_comparison.png` | GitHub | Confusion matrix comparison for RQ3/RQ4 cross-domain results |
| `data/results/stage3/fig_stage3_model_comparison.png` | GitHub | Model architecture progression figure |

### Stage 4 — Document-Level Aggregation

#### PaperMill evaluation

| File | Location | Purpose |
|---|---|---|
| `data/results/papermill/papermill_stage4_full_eval.json` | GitHub | Unified 126-pair eval: all 6 aggregation strategies + Stage 1 fusion; primary PaperMill Stage 4 result |
| `data/results/papermill/papermill_stage4_text_only_eval.json` | GitHub | Text-available subset eval (96 pairs with at least one side full text) |
| `data/results/papermill/papermill_stage4_excerpt_scores.parquet` | Local only (gitignored — licensed FullTextStore text) | Per-excerpt s_ij cross-encoder scores for all 126 pairs; used by `05_stage4_aggregation.ipynb` |
| `data/results/papermill/papermill_fulltexts_coverage.json` | Local only (gitignored — contains internal EIDs) | Coverage report: which EIDs have full text on FullTextStore S3 |
| `data/results/papermill/fig_cm_papermill.png` | GitHub | Confusion matrix for best Stage 4 strategy on PaperMill |

#### PAN 2025 end-to-end evaluation

| File | Location | Purpose |
|---|---|---|
| `data/results/stage4/pan2025_e2e_v2_results.json` | GitHub | True e2e eval (2,000 doc pairs, 215 pos): top-3/top-5 PR-AUC=0.879, max-pool=0.864, attn-MIL=0.740; oracle=0.991; Stage 2 bottleneck=11.2 pp |
| `dbfs:/FileStore/thesis/models/stage4/pan2025_e2e_v2_results.json` | DBFS | Source file — downloaded from here |
| `dbfs:/FileStore/thesis/models/stage4/pan2025_excerpt_scores.parquet` | DBFS only | All 447K PAN 2025 excerpt scores with s_ij + truncated text — reproducibility artifact |

---

## Model Checkpoints

| Checkpoint | Location | Purpose |
|---|---|---|
| `models/stage3/modernbert-best/` | Local | FP-trained ModernBERT: threshold=0.17, F1=0.982; used for all cross-domain eval and PaperMill Stage 4 |
| `models/stage3/modernbert-pan-best/` | Local | PAN-trained ModernBERT: threshold=0.19, F1=0.998; in-domain upper bound for RQ3.4 transfer matrix |
| `dbfs:/FileStore/thesis/models/stage3/modernbert-best` | DBFS | DBFS copy of FP-trained checkpoint for Databricks eval scripts |

---

## Pipeline Code

| Module | Purpose |
|---|---|
| `pipeline/__init__.py` | Package init |
| `pipeline/evaluation.py` | Shared metrics: PR-AUC, P@k, Brier, ECE, bootstrap CIs — used by all stages |
| `pipeline/stage1/metrics.py` | 9 bibliographic similarity measures (containment, Jaccard, cosine, etc.) |
| `pipeline/stage2/align.py` | E5/TF-IDF/SBERT alignment + sliding window ablation + hard negative mining |
| `pipeline/stage2/embed.py` | E5-large-v2 embedding wrapper with batching and GPU/CPU fallback |
| `pipeline/stage2/rerank.py` | Cross-encoder re-ranking utilities |
| `pipeline/stage2/split.py` | Stage 3 training pair construction from Stage 2 alignment output |
| `pipeline/stage2/pan2025_eval.py` | PAN 2025 character-offset XML parsing + retrieval evaluation (R@k) |
| `pipeline/stage3/split.py` | Document-level train/val/test split (800/100/100 docs, seed=42) |
| `pipeline/stage3/train.py` | Cross-encoder fine-tuning loop (HuggingFace Trainer wrapper) |
| `pipeline/stage3/evaluate.py` | Test evaluation: overall F1, rank-1 F1, per-LLM breakdown |
| `pipeline/stage4/aggregate.py` | Document aggregation strategies: max, mean, top-k, attention-MIL |

---

## Scripts

### Data preparation

| Script | Purpose |
|---|---|
| `scripts/data/pan2025_build_pairs.py` | PAN 2025 zip → 447,400 balanced excerpt pairs (`--split {train,val}`) |
| `scripts/data/pan2025_imbalanced_splits.py` | Builds imbalanced PAN splits for class-ratio ablation experiment |
| `scripts/data/fetch_papermill_fulltexts.py` | Fetches full texts from FullTextStore S3 for PaperMill EIDs |
| `scripts/data/papermill_neg_containment.py` | Computes containment scores for PaperMill negative candidate pairs |

### Training (Databricks GPU)

| Script | Purpose |
|---|---|
| `scripts/training/train_bert.py` | Fine-tune BERT-base on Fake Papers |
| `scripts/training/train_roberta.py` | Fine-tune RoBERTa-base |
| `scripts/training/train_deberta.py` | Fine-tune DeBERTa-v3-base |
| `scripts/training/train_modernbert.py` | Fine-tune ModernBERT-base on FP → produces `modernbert-best` |
| `scripts/training/train_modernbert_pan.py` | Fine-tune ModernBERT on PAN 2025 training pairs → produces `modernbert-pan-best` |
| `scripts/training/train_biobert.py` | Fine-tune BioBERT on Fake Papers |
| `scripts/training/train_biobert_bioonly.py` | Fine-tune BioBERT on biology-only FP subset |
| `scripts/training/train_bert_bioonly.py` | Fine-tune BERT on biology-only FP subset |
| `scripts/training/train_scibert.py` | Fine-tune SciBERT on Fake Papers |

### Evaluation — Databricks GPU

| Script | Purpose |
|---|---|
| `scripts/evaluation/databricks/eval_universal.py` | Evaluate any checkpoint on Fake Papers test set |
| `scripts/evaluation/databricks/eval_stage3_pan2025_oracle.py` | Stage 3 oracle eval on PAN 2025 447K excerpt pairs (ground-truth alignment) |
| `scripts/evaluation/databricks/eval_stage4_oracle_datasets.py` | Stage 4 aggregation on PaperMill/FP/PAN oracle pairs |
| `scripts/evaluation/databricks/stage4_papermill_full_eval.py` | Unified 126-pair PaperMill e2e eval (E5→MB→aggregation); generates `papermill_stage4_full_eval.json` |
| `scripts/evaluation/databricks/stage4_papermill_pan_eval.py` | PaperMill eval using PAN-trained ModernBERT checkpoint |
| `scripts/evaluation/databricks/eval_pan_e2e.py` | True end-to-end PAN 2025 eval (Stage 2 E5 + Stage 3 MB + Stage 4); generates `pan2025_e2e_v2_results.json` |
| `scripts/evaluation/databricks/eval_pan_stage2.py` | Stage 2 R@K on all 7,976 PAN 2025 doc pairs (full retrieval, not spot-check) |
| `scripts/evaluation/databricks/eval_plagbench.py` | PlagBench cross-dataset eval for all Stage 3 models |
| `scripts/evaluation/databricks/eval_biology_only.py` | Biology-only subset eval for domain ablation |

### Evaluation — Local

| Script | Purpose |
|---|---|
| `scripts/evaluation/local/eval_pan_indomain.py` | PAN in-domain eval using `modernbert-pan-best`; generates `cross_dataset_pan2025_modernbert-pan-best.json` |
| `scripts/evaluation/local/plot_confusion_matrices.py` | Generates `fig_cm_fp_indomain.png` and `fig_cm_rq34_comparison.png` |
| `scripts/evaluation/local/stage4_papermill_full_eval.py` | Local version of PaperMill Stage 4 eval (CPU-friendly, no GPU required) |
| `scripts/evaluation/local/stage4_papermill_text_only_eval.py` | PaperMill Stage 4 eval restricted to text-available pairs only |
| `scripts/evaluation/statistical_tests.py` | Mann-Whitney U and bootstrap significance tests for all main results |

### LLM prompting

| Script | Purpose |
|---|---|
| `scripts/llm_prompting/llm_fp_haiku.py` | Haiku simple prompt on Fake Papers (AWS Bedrock) |
| `scripts/llm_prompting/llm_fp_sonnet.py` | Sonnet simple prompt on Fake Papers (AWS Bedrock) |
| `scripts/llm_prompting/llm_fp_gpt.py` | GPT-5.4 / GPT-5.4-mini prompts on Fake Papers (Azure OpenAI) |
| `scripts/llm_prompting/llm_pan_haiku_full.py` | Haiku simple prompt on full 447K PAN pairs |
| `scripts/llm_prompting/llm_pan_sonnet_full.py` | Sonnet simple prompt on PAN 50K stratified subsample |
| `scripts/llm_prompting/llm_pan_gpt_full.py` | GPT-5.4 / GPT-5.4-mini prompts on PAN 50K subsample (Azure OpenAI) |

### Figures

| Script | Purpose |
|---|---|
| `scripts/figures/generate_thesis_figures.py` | Master figure generator — regenerates all thesis figures from result files |
| `scripts/figures/generate_heatmap.py` | Generates cross-dataset heatmap (`fig_cross_dataset_heatmap.png`, `fig_stage3_heatmap.png`) |
| `scripts/figures/generate_pr_curves.py` | Generates PR curves (`fig_stage3_pr_curve.png/pdf`) |
| `scripts/figures/generate_evidence_figures.py` | Generates Stage 1 evidence figures (`fig_stage1_evidence.png`) |

---

## Notebooks

### Analysis (reproducibility + thesis analysis)

| Notebook | Cells executed | Purpose |
|---|---|---|
| `notebooks/analysis/01_eda.ipynb` | Exploratory data analysis: dataset statistics, label distributions, class balance across all four datasets |
| `notebooks/analysis/02_stage1_bibliographic_overlap.ipynb` | Stage 1 analysis: PR-AUC per measure, Mann-Whitney significance tests, RQ1 answer (containment PR-AUC=0.792, r=0.848) |
| `notebooks/analysis/03_stage2_alignment.ipynb` | Stage 2 experiments: Recall@k curves, PAN cross-doc evaluation (spot-check R@5=0.307 → 50K R@5=0.873), sliding window ablation |
| `notebooks/analysis/04_stage3_classification.ipynb` | Stage 3 results: three-paradigm comparison (embedding vs LLM vs fine-tuned), per-LLM breakdown, PAN 447K + PlagBench cross-dataset evaluation |
| `notebooks/analysis/05_stage4_aggregation.ipynb` | Stage 4 aggregation: PAN 2025 e2e results (top-3 PR-AUC=0.879), calibration analysis, RQ4 + RQ5 answer cells |

### Data preparation

| Notebook | Purpose |
|---|---|
| `notebooks/data_prep/fetch_papermill_s3.ipynb` | PaperMill data fetch from FullTextStore S3: paper metadata → EIDs → negative pair construction |
| `notebooks/data_prep/parse_fakepapers_data.ipynb` | Fake Papers raw S3 data → structured parquet; Databricks only |
| `notebooks/data_prep/parse_pan2025_data.ipynb` | PAN 2025 zip → structured parquet (pairs + character-offset annotations) |
| `notebooks/data_prep/parse_plagbench_data.ipynb` | PlagBench CSV → eval-ready parquet (label → 0/1) |
| `notebooks/data_prep/parse_expert_data.ipynb` | SME (subject matter expert) annotation data parsing; supplementary dataset |

---

## Configuration Files

| File | Purpose |
|---|---|
| `configs/pipeline.yaml` | End-to-end pipeline configuration: model paths, thresholds, top-k settings |
| `configs/stage1.yaml` | Stage 1 configuration: measure weights, containment threshold for gating |
| `configs/stage2.yaml` | Stage 2 configuration: E5 model, chunk size, stride, top-k candidates |
| `pyproject.toml` | Python package dependencies (managed via `uv`) |
| `uv.lock` | Locked dependency versions for reproducibility |
| `.python-version` | Python version pin (`3.11`) |
| `run_pipeline.sh` | Shell script to run end-to-end pipeline on a new document pair |
| `utils.py` | Shared utilities: logging setup, path helpers, JSON serialisation |

---

## Logs

Runtime logs in `logs/` and `data/results/stage3/*.log` — execution records for LLM API calls and Databricks runs. Not required for reproducibility; useful for debugging API error rates and run timing.

---

## DBFS Artifacts (Databricks only)

| Path | Purpose |
|---|---|
| `dbfs:/FileStore/thesis/models/stage3/modernbert-best` | DBFS copy of FP-trained checkpoint for GPU eval scripts |
| `dbfs:/FileStore/thesis/models/stage4/papermill_stage4_full_eval.json` | DBFS copy of PaperMill Stage 4 eval result |
| `dbfs:/FileStore/thesis/models/stage4/pan2025_e2e_v2_results.json` | E2E PAN 2025 result (source of truth) |
| `dbfs:/FileStore/thesis/models/stage4/pan2025_excerpt_scores.parquet` | All 447K PAN excerpt scores — reproducibility artifact |
| `dbfs:/FileStore/thesis/models/stage4/pan_e2e_phase2_checkpoint.json` | Phase 2 checkpoint from e2e scoring run |
