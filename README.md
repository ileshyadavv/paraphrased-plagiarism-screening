# Scalable Detection of Paraphrased Plagiarism in Scientific Publishing

Code accompanying an anonymous COLING 2027 Industry Track submission.

---

## Overview

This project builds a four-stage pipeline that detects paraphrased plagiarism between scientific papers even when the text has been rewritten by an LLM. The pipeline is designed for editorial triage: given a candidate document pair (A, B), it produces a risk score for ranking whether B contains paraphrased content derived from A. The score is intended for ranking and triage; it is not necessarily a calibrated probability.

```
Stage 1 — Structural Prior       pipeline/stage1/        Bibliographic overlap (7 measures reported)
Stage 2 — Dense Alignment        pipeline/stage2/        E5-large-v2 paragraph retrieval, k=5
Stage 3 — Paraphrase Detection   pipeline/stage3/        Cross-encoder fine-tuning (4 architectures)
Stage 4 — Document Aggregation   pipeline/stage4/        Parameter-free pooling + late fusion
```

Aggregate result files (JSON, figures) are in `data/results/`. Notebook outputs have been cleared in this anonymised copy, and several intermediate parquet files referenced by the notebooks are not distributed (see `docs/dataset_registry.md`).

---

## Setup

We use `uv` for dependency management. See the [uv docs](https://docs.astral.sh/uv/getting-started/first-steps/) for installation, then:

```bash
uv sync
```

Create a `.env` file from the provided example. `AWS_CA_BUNDLE` should point to the `certifi/cacert.pem` bundle in your virtual environment. AWS CLI v2 must be installed and configured.

> **Note on reproducibility:** Training and GPU evaluation scripts (`scripts/training/`, `scripts/evaluation/databricks/`) are written for the publisher's internal Databricks cluster and are not directly runnable outside that environment. To re-run training, you will need your own Databricks cluster (or EC2 / local GPU) and access to the Fake Papers dataset (restricted publisher licence — not included in this repo). Aggregate result JSONs and figures are in `data/results/`. Notebooks that read only these files run locally; notebooks that need intermediate parquet files (e.g. `stage1_eval_all_pairs.parquet`, excerpt scores) cannot be re-run without the restricted data. The PaperMill gold-standard evaluation data is internal to the publisher and is not distributed with this repo.

**Databricks Connect** (required for GPU training and BibDB queries): configure `configs/pipeline.yaml` with your own Databricks mount paths (replace `<your-databricks-mount>` placeholders). The `databricks-connect` version must match the cluster runtime; update with `uv add databricks-connect==<version>` if needed.

> The repo uses two Databricks clusters:  
> `DEFAULT` — general-purpose (BibDB queries, data prep, cheap)  
> `GPU` — g4dn.4xlarge / NVIDIA T4 (embedding inference, Stage 3 training)

---

## Repository Structure

```
configs/
  pipeline.yaml          Global config: data paths, S3 mounts, stage registry
  stage1.yaml            Stage 1 hyperparameters (measures, bootstrap, evaluation)
  stage2.yaml            Stage 2 hyperparameters (models, k, ablation flags)

pipeline/
  stage1/metrics.py      bibliographic similarity measures (library, no side effects)
  stage2/align.py        Bi-encoder alignment + sliding window + hard negative mining
  stage2/embed.py        TF-IDF encoder
  stage2/rerank.py       Cross-encoder re-ranker (MS MARCO MiniLM)
  stage2/pan2025_eval.py PAN 2025 XML parsing + retrieval evaluation
  stage2/split.py        Stage 2 → Stage 3 training pair construction
  stage3/split.py        Document-level train/val/test split (800/100/100 docs)
  stage3/train.py        TrainConfig dataclass + run_training() for local use
  stage3/evaluate.py     Test evaluation: overall F1, rank-1 F1, per-LLM breakdown
  evaluation.py          Shared metrics: PR-AUC, MAP, P@k, Brier, bootstrap CIs

scripts/training/
  train_bert.py             BERT-base training (GPU, Databricks)
  train_roberta.py          RoBERTa-base training
  train_deberta.py          DeBERTa-v3-base training
  train_modernbert.py       ModernBERT-base training (eager attn on T4)
  train_biobert.py          BioBERT training (H3b domain pre-training ablation)
  train_scibert.py          SciBERT training (H3b)
  train_bert_bioonly.py     BERT-base on biology-only data (3rd-axis ablation)
  train_biobert_bioonly.py  BioBERT on biology-only data
  train_modernbert_pan.py            ModernBERT trained on PAN 2025 (reverse cross-dataset, RQ3.4)

scripts/evaluation/
  databricks/eval_universal.py           Universal evaluator: overall + rank-1 F1, per-LLM, CIs
  databricks/eval_stage3_pan2025_oracle.py  PAN 2025 cross-dataset eval (GPU)
  databricks/eval_plagbench.py           PlagBench cross-dataset eval (GPU)
  databricks/eval_pan_stage2.py          PAN 2025 Stage 2 (E5 retrieval) eval (GPU)
  databricks/eval_pan_e2e.py             PAN 2025 end-to-end pipeline eval (GPU)
  databricks/eval_stage4_oracle_datasets.py  Stage 4 aggregation eval: PaperMill + FP + PAN
  databricks/eval_biology_only.py        Biology-only subset eval (H3b ablation)
  databricks/stage4_papermill_full_eval.py  GPU inference only — E5 + ModernBERT scoring → excerpt scores parquet
  databricks/stage4_papermill_pan_eval.py   Stage 4 cross-domain: PAN-trained MB on PaperMill

scripts/evaluation/local/
  stage4_papermill_full_eval.py      System-level eval: all 126 pairs, text-missing → score=0
  stage4_papermill_text_only_eval.py Model-quality eval: text-available pairs only, missing omitted
  plot_confusion_matrices.py      Confusion matrix figures for thesis

scripts/llm_prompting/
  llm_fp_haiku.py        Claude Haiku — 4 paradigms on Fake Papers full test set (12,340 pairs): v1-zeroshot, v1-fewshot, simple-zeroshot, simple-fewshot
  llm_fp_sonnet.py       Claude Sonnet 4.6 — 3 paradigms on Fake Papers full test set: v1-zeroshot, simple-zeroshot, simple-fewshot
  llm_fp_gpt.py          GPT-5.4 + GPT-5.4-mini — 4 paradigms on Fake Papers full test set: zeroshot + fewshot × 2 models (Azure OpenAI)
  llm_pan_haiku_full.py    Claude Haiku — full PAN 447K pairs with checkpointing; produces F1-macro=0.968/0.977 (zeroshot/fewshot) used in thesis table
  llm_pan_sonnet_full.py   Claude Sonnet 4.6 — full PAN 447K pairs with checkpointing; ~24h at 5 workers
  llm_pan_gpt_full.py      GPT-5.4 + GPT-5.4-mini — full PAN 447K pairs with checkpointing; 4 experiments (2 models × 2 paradigms); Azure OpenAI

scripts/data/
  papermill_neg_containment.py      PaperMill negative pair construction (containment threshold)
  pan2025_build_pairs.py         PAN 2025 pair construction (447K pairs)
  pan2025_imbalanced_splits.py   Builds class-ratio ablation splits at 9.9% prevalence (splits created; downstream training/eval not run)
  fetch_papermill_fulltexts.py      Fetch PaperMill full texts from DBFS to local

notebooks/analysis/
  01_eda.ipynb                       Full EDA across all datasets
  02_stage1_bibliographic_overlap.ipynb  Stage 1 full analysis + figures
  03_stage2_alignment.ipynb          Stage 2 alignment experiments + ablations
  04_stage3_classification.ipynb     Stage 3 results: split verification, training, eval
  05_stage4_aggregation.ipynb        Stage 4 document aggregation analysis

notebooks/data_prep/
  fetch_papermill_s3.ipynb          Data fetch: PaperMill full texts + reference lists
  parse_fakepapers_data.ipynb    Parse Fake Papers Parquet schema
  parse_pan2025_data.ipynb       Parse PAN 2025 XML → structured parquet
  parse_plagbench_data.ipynb     Normalise PlagBench CSV
  parse_expert_data.ipynb           Parse PaperMill SME investigation file

utils.py        Databricks/Spark session helpers, AWS SSO, Bedrock LLM client
```

---

## Pipeline Execution

**There is no single orchestrator script.** The pipeline is run stage by stage through numbered notebooks, with GPU training steps executed separately on Databricks. `configs/pipeline.yaml` is the configuration hub; `pipeline/` contains reusable library code that the notebooks import.

The canonical execution order is:

### 1. Preprocessing

| Step | Notebook / Script | Cluster | Output |
|------|------------------|---------|--------|
| Fetch PaperMill full texts + reference lists | `notebooks/data_prep/fetch_papermill_s3.ipynb` | DEFAULT | `data/raw/papermill/papermill_full_texts.parquet`, `data/raw/papermill/papermill_reference_lists.parquet` |
| Construct PaperMill negative pairs (Stage 1 eval) | `scripts/data/papermill_neg_containment.py` | DEFAULT | 110 negatives (35 hard / 64 medium / 11 easy); hard-tier sampling window containment ∈ [0.1, 0.4], observed hard range 0.10–0.27 |
| Parse Fake Papers | `notebooks/data_prep/parse_fakepapers_data.ipynb` | DEFAULT | flattened paragraphs ready for Stage 2 |
| Build PAN 2025 pairs (full validation, 7,976 doc pairs) | `scripts/data/pan2025_build_pairs.py` | local | `data/results/stage3/pan2025_val_pairs.parquet` (447K pairs, authentic negatives from zero-plagiarism doc pairs) |
| Normalise PlagBench | `notebooks/data_prep/parse_plagbench_data.ipynb` | local | `data/results/stage3/plagbench_pairs.parquet` |

**Library modules used:** `utils.py` (`get_spark()`, `get_spark_gpu()`), `pipeline/stage2/pan2025_eval.py` (XML parsing).

**Data sources:**
- PaperMill: S3 snapshot + BibDB (the publisher's internal BibDB table on DEFAULT cluster)
- Fake Papers: `<your-databricks-mount>/synthetic_content_discovery_track_1k_sample`
- PAN 2025: [Zenodo 14969012](https://zenodo.org/records/14969012) — download separately, >2 GB
- PlagBench: download from [arXiv 2406.16288](https://arxiv.org/abs/2406.16288); place at `data/raw/plagbench/plagbench_eval.csv`

---

### 2. Candidate Pair Generation (Stage 2)

**Notebook:** `notebooks/analysis/03_stage2_alignment.ipynb`  
**Cluster:** GPU (embedding inference via pandas UDFs on T4)

**Library modules:**
- `pipeline/stage2/align.py` — bi-encoder alignment, sliding window, `align_document_pair()`, `mine_hard_negatives()`
- `pipeline/stage2/embed.py` — `TFIDFEncoder`
- `pipeline/stage2/rerank.py` — `CrossEncoderReranker` (used in ablation only)
- `pipeline/stage2/split.py` — constructs Stage 3 training pairs from alignment output

**Output:**
- `data/results/stage2/stage3_training_pairs.parquet` — 120,405 (query, source, label) pairs before filtering. `pipeline/stage3/split.py` then removes identical-text positives, queries under 20 characters, conflicting labels and exact duplicates, leaving 120,332 pairs (95,744 / 12,248 / 12,340 train/val/test).
- `data/results/stage2/hard_negatives.parquet` — 60,659 hard negative triplets for optional E5 fine-tuning
- `data/results/papermill/stage2_aligned_paragraphs.parquet` — 985 PaperMill alignment candidates (9 pairs)

**Stage 3 split** (run after Stage 2):
```bash
# locally, after stage3_training_pairs.parquet is available
python -c "from pipeline.stage3.split import build_split; build_split(...)"
```
Or run the split cell in `notebooks/analysis/04_stage3_classification.ipynb`. Output: `data/results/stage3/train.parquet`, `val.parquet`, `test.parquet` (800/100/100 document-level, zero EID overlap).

---

### 3. Paraphrase Detection — Stage 3 Training

Training runs on the Databricks GPU cluster. Scripts are in `scripts/training/` and must be submitted via the Databricks CLI:

```bash
# Upload (if changed)
databricks fs cp scripts/training/train_bert.py \
  dbfs:/FileStore/thesis/scripts/stage3_train_bert.py --overwrite

# Submit (CLI v0.18.0 syntax)
databricks runs submit --json '{
  "existing_cluster_id": "<gpu-cluster-id>",
  "spark_python_task": {
    "python_file": "dbfs:/FileStore/thesis/scripts/stage3_train_bert.py"
  },
  "run_name": "bert-base-train"
}'
```

Run one script per model. Each script is self-contained and follows the same training procedure:

| Local script | DBFS name | Model | LR candidates | Note |
|--------|--------|-------|--------------|------|
| `train_bert.py` | `stage3_train_bert.py` | `bert-base-uncased` | fixed `2e-5` | No LR screen; canonical lower bound |
| `train_roberta.py` | `stage3_train_roberta.py` | `roberta-base` | `{1e-5, 2e-5, 5e-5}` | Phase 1 screen + Phase 2 full |
| `train_deberta.py` | `stage3_train_deberta.py` | `microsoft/deberta-v3-base` | `{7e-6, 1.5e-5, 3e-5}` | He et al. 2023 anchor |
| `train_modernbert.py` | `stage3_train_modernbert.py` | `answerdotai/ModernBERT-base` | `{5e-6, 1e-5, 3e-5}` | Warner et al. 2024; eager attn on T4 |
| `train_biobert.py` | `stage3_train_biobert.py` | `dmis-lab/biobert-base-cased-v1.2` | `{5e-6, 1e-5, 5e-5}` | H3b domain ablation |
| `train_scibert.py` | `stage3_train_scibert.py` | `allenai/scibert_scivocab_uncased` | `{5e-6, 1e-5, 5e-5}` | H3b domain ablation |
| `train_bert_bioonly.py` | `stage3_train_bert_bioonly.py` | `bert-base-uncased` | `{5e-6, 1e-5, 3e-5}` | H3b biology-only fine-tuning data |
| `train_biobert_bioonly.py` | `stage3_train_biobert_bioonly.py` | `dmis-lab/biobert-base-cased-v1.2` | `{5e-6, 1e-5, 3e-5}` | H3b biology-only fine-tuning data |
| `train_modernbert_pan.py` | `train_modernbert_pan.py` | `answerdotai/ModernBERT-base` | `{5e-6, 1e-5, 3e-5}` | Reverse cross-dataset: trained on PAN 2025 |

**All scripts share:**
- Successive halving: 1-epoch LR screen → 3-epoch full training with best LR
- `AdamW`, `weight_decay=0.0`, `warmup_ratio=0.1`
- Effective batch = 32; `DataCollatorWithPadding` (dynamic padding)
- Threshold tuned on val set by argmax macro-F1 over `t ∈ [0.1, 0.9]`

**Exceptions:**
- ModernBERT uses `fp32` (not fp16), `bs=8`/`grad_accum=4`, eager attention — fp16 NaN on T4
- BERT/RoBERTa/DeBERTa/BioBERT/SciBERT use `fp16=True`, `bs=16`/`grad_accum=2`
- Fake Papers models: `CrossEntropyLoss(weight=[1.0, w_pos])` where `w_pos ≈ 9.1` + T5-3B 3× oversampling
- `train_modernbert_pan.py` (PAN-trained): balanced dataset, no class weighting, no T5 oversampling

**Checkpoints saved to:** `dbfs:/FileStore/thesis/models/stage3/{model}-best/`

**Result JSONs saved to:** `dbfs:/FileStore/thesis/models/stage3/{model}-results.json`

---

### 4. Evaluation / Benchmarking

**Step 1 — Download result JSONs locally:**
```bash
for model in bert-base roberta deberta modernbert; do
  databricks fs cp dbfs:/FileStore/thesis/models/stage3/${model}-results.json \
    data/results/stage3/${model}-results.json
done
```

**Step 2 — Test evaluation** (overall F1 + rank-1 F1 + per-LLM):
```bash
# CLI v0.18.0 syntax — tokenizer loaded from checkpoint dir (saved there during training)
databricks runs submit --json '{
  "existing_cluster_id": "<gpu-cluster-id>",
  "spark_python_task": {
    "python_file": "dbfs:/FileStore/thesis/scripts/stage3_eval_universal.py",
    "parameters": [
      "--ckpt",      "/dbfs/FileStore/thesis/models/stage3/bert-base-best",
      "--tokenizer", "/dbfs/FileStore/thesis/models/stage3/bert-base-best",
      "--model-key", "bert-base"
    ]
  },
  "run_name": "bert-base-eval"
}'
```

**Library module used:** `pipeline/stage3/evaluate.py` — same logic as the Databricks eval script, callable locally for small-scale verification.

**Step 3 — Display results:**
Open `notebooks/analysis/04_stage3_classification.ipynb`. Cells load the downloaded result JSONs, build the comparison table, and generate `data/results/stage3/fig_stage3_model_comparison.png`.

**Metrics reported:**
- Val F1 (macro, threshold-tuned) — used for model selection and HP tuning
- Test F1 overall — primary classification metric on full held-out test set
- Test F1 rank-1 — restricted to rank-1 retrieval pairs (hardest subset: mean cosine 0.947 > positive mean 0.916)
- PR-AUC — prioritised over ROC-AUC given the ~10% positive rate (9.9% train, 10.1% test)
- Per-LLM F1 — stratified by paraphrasing model (T5-3B expected hardest)

**LLM baseline evaluation on Fake Papers (full 12,340-pair test set):**
```bash
# Run locally via AWS Bedrock SSO (my-aws-profile profile)
.venv/bin/python3 scripts/llm_prompting/llm_fp_haiku.py   # all 4 Haiku paradigms
.venv/bin/python3 scripts/llm_prompting/llm_fp_sonnet.py  # 3 Sonnet paradigms
# Run via Azure OpenAI (requires AZURE_OPENAI_API_KEY in .env)
.venv/bin/python3 scripts/llm_prompting/llm_fp_gpt.py     # GPT-5.4 + mini, zeroshot + fewshot (4 experiments)
```
Each script skips already-completed experiments (skip-if-exists). Results written to `data/results/stage3/llm-fp-{model}-{paradigm}-results.json`. Best FP result: Sonnet simple few-shot F1=0.872 vs ModernBERT F1=0.982. The v1 (structured CoT) prompt predicts almost all pairs negative on this ~10%-positive test set; the cause was not isolated.

**LLM model comparison on PAN 2025 (full 447K pairs — apples-to-apples with PLM results):**
```bash
.venv/bin/python3 scripts/llm_prompting/llm_pan_haiku_full.py   # DONE — F1=0.968/0.977; ~4h, 30 workers, checkpointed
.venv/bin/python3 scripts/llm_prompting/llm_pan_sonnet_full.py  # ~24h, 5 workers, checkpointed
.venv/bin/python3 scripts/llm_prompting/llm_pan_gpt_full.py     # ~6-10h per experiment, 15/20 workers, checkpointed; 4 experiments
```
All scripts checkpoint every 5,000 pairs and resume automatically. Results written to `data/results/stage3/llm-pan-{model}-full-simple-{paradigm}-results.json`. Metrics: f1_macro, f1_positive, pr_auc, by_obfuscation breakdown. PR-AUC (average precision) is computed from GPT token log-probabilities and from Claude verbalised confidence; the latter is not a predicted probability and is not directly comparable.

**Cross-dataset evaluation:**
- PAN 2025 (arXiv, 7,976 doc pairs): `scripts/data/pan2025_build_pairs.py` builds 447K pairs with authentic PAN negatives. GPU eval: `scripts/evaluation/databricks/eval_stage3_pan2025_oracle.py`.
- PlagBench (1080 pairs, paraphrase/verbatim/summary): `scripts/evaluation/databricks/eval_plagbench.py`. Results in `data/results/stage3/cross_dataset_{pan2025,plagbench}_{model}.json` (one file per model).

**Stage 1 evaluation:** `notebooks/analysis/02_stage1_bibliographic_overlap.ipynb` — fully self-contained, runs locally using `pipeline/stage1/metrics.py` and `data/results/papermill/stage1_eval_all_pairs.parquet`.

**Stage 2 evaluation:** `notebooks/analysis/03_stage2_alignment.ipynb` — Recall@k reported inline; results also in `data/results/stage2/stage2_all_results.json` and `pan2025_stage2_results.json`.

---

### 5. Ablation Experiments

Ablations are documented and results are embedded in the relevant notebooks. They are **not config-driven** (flipping a YAML flag does not re-run an ablation); each ablation is a clearly labelled section within its notebook.

**Stage 1 ablations** — `notebooks/analysis/02_stage1_bibliographic_overlap.ipynb`:
- Measures implemented: Jaccard, Containment, Overlap (directional), Weighted Jaccard, TF-IDF cosine, LCS ratio, Rare overlap, KL divergence (year). Seven are reported in the paper (directional overlap is omitted).
- Negative tier evaluation: easy-only (superseded) vs 3-tier (hard/medium/easy)
- Adversarial robustness simulation (reference removal)
- All controlled by the cells in the notebook; no external config needed

**Stage 2 ablations** — `notebooks/analysis/03_stage2_alignment.ipynb`:

| Section | Ablation | Finding |
|---------|----------|---------|
| §3b | Hybrid BM25+E5 (RRF) | Degrades R@1 −0.009; rejected |
| §3c | Hard negative mining | 60,659 triplets for optional E5 fine-tuning |
| §3d | MS MARCO cross-encoder reranking | Degrades R@1 −0.076; task mismatch |
| §3e | Sentence-level E5 alignment | Degrades R@1 −0.017; paragraph is correct unit |

Each is a self-contained code cell group in the notebook. To re-run a specific ablation, run only its section. The `stage2.yaml` config documents the hyperparameters for each (`rrf_k`, `rerank_k`, etc.) but the notebook does not read the YAML at runtime — the values are inlined for transparency.

**Stage 3 ablation** — the four-model progression itself is the ablation:
- BERT-base (lower bound) → RoBERTa-base (pretraining quality) → DeBERTa-v3-base (attention mechanism) → ModernBERT-base (long context + efficiency)
- Each model isolates one architectural variable while holding all other training choices constant
- `notebooks/analysis/04_stage3_classification.ipynb` displays the comparison

**Stage 4 ablations** — `notebooks/analysis/05_stage4_aggregation.ipynb`:
- Aggregation strategies compared: max pooling, mean pooling, top-3/5/10 mean, softmax-weighted pooling (parameter-free; stored as `attn_mil` in result files)
- Structural prior integration: late fusion with alpha ∈ {0.3, 0.5, 0.7}
- Best: top-10 mean + Stage 1 fusion (alpha=0.3) — see Results Summary below

---

## Which Parts Are Production vs Exploratory

| Location | Role |
|----------|------|
| `pipeline/` | **Production library.** Pure functions, importable from anywhere, no side effects. Version-controlled and tested. |
| `scripts/training/` | **Production training scripts.** GPU training on Databricks. Upload to DBFS then submit. |
| `scripts/evaluation/databricks/` | **Production eval scripts.** GPU evaluation on Databricks. All 9 scripts require a GPU cluster. |
| `notebooks/analysis/02_stage1_bibliographic_overlap.ipynb` | Requires `stage1_eval_all_pairs.parquet` (not distributed); outputs cleared in this copy. |
| `notebooks/analysis/03_stage2_alignment.ipynb` | **Production + ablations.** Core alignment results are authoritative; ablation cells are documented experiments. GPU cells require Databricks Connect. |
| `notebooks/analysis/04_stage3_classification.ipynb` | **Production** (results display + cross-dataset eval). Training happens via Databricks scripts. |
| `notebooks/data_prep/fetch_papermill_s3.ipynb`, `parse_*.ipynb` | **Production data prep.** Run once to produce data files; not re-run unless data changes. |
| `notebooks/analysis/01_eda.ipynb` | **Exploratory.** Not part of the pipeline; dataset characterisation only. |
| `configs/*.yaml` | **Configuration documentation.** Hyperparameters are grounded and cited; not all are read at runtime (see note below). |

**Note on configs:** `pipeline.yaml` is read by `utils.py` for cluster profiles and data paths. `stage1.yaml` and `stage2.yaml` document hyperparameter choices with citations but are not programmatically consumed by the notebooks at runtime — values are inlined in the notebook cells. This is intentional: inlining makes each notebook fully self-contained and avoids silent config drift.

---

## Reproducibility

The repository is fully reproducible given access to:
1. Databricks workspace (the publisher internal) — for BibDB queries, GPU training, and embedding inference
2. S3 bucket `<your-s3-bucket>/` — for Fake Papers and large intermediate files
3. PAN 2025 full dataset — download from [Zenodo 14969012](https://zenodo.org/records/14969012)

Steps to reproduce from scratch:
```
1. uv sync
2. Configure .env (AWS SSO, Databricks profile)
3. Run notebooks/data_prep/fetch_papermill_s3.ipynb         → PaperMill data
4. Run notebooks/data_prep/parse_fakepapers_data.ipynb   → Fake Papers parsed
5. Run notebooks/analysis/02_stage1_bibliographic_overlap.ipynb  → Stage 1 results + figures
6. Run notebooks/analysis/03_stage2_alignment.ipynb        → Stage 2 results + Stage 3 training pairs
7. python -c "from pipeline.stage3.split import ..."  → train/val/test split
8. databricks runs submit --json '{...stage3_train_*.py...}'  → Stage 3 training (one per model, see §3)
9. databricks runs submit --json '{...stage3_eval_universal.py...}'  → Test evaluation (see §4)
10. Run notebooks/analysis/04_stage3_classification.ipynb  → Results display + figures
```

For reviewers without Databricks access: aggregate result JSONs and figures are under `data/results/`. Intermediate parquet files are not distributed, and notebook outputs were cleared for anonymisation, so the notebooks document the procedure rather than display results.

---

## Datasets

| Dataset | Access | Stage(s) | Size |
|---------|--------|----------|------|
| PaperMill (gold standard) | the publisher internal | 1, 2, 3, 4 | 16 confirmed pairs |
| Fake Papers | publisher S3 | 2, 3, 4 | 24,382 paragraphs, 5 LLMs |
| PAN 2025 | [Zenodo 14969012](https://zenodo.org/records/14969012) (public) | 2, 3, 4 | 50-doc spot check in repo; full >2 GB |
| PlagBench | [arXiv 2406.16288](https://arxiv.org/abs/2406.16288) (public) | 3, 4 | 1,080 eval pairs |

Full dataset registry: `docs/dataset_registry.md`

---

## Results Summary

Full results with per-RQ breakdowns: `notebooks/analysis/04_stage3_classification.ipynb`, `notebooks/analysis/05_stage4_aggregation.ipynb`.

**Stage 1** (bibliographic overlap, PaperMill, n=126 pairs, 16 pos + 110 neg, 3-tier negatives):

| Measure | PR-AUC | Note |
|---------|--------|------|
| Jaccard | 0.866 | Highest PR-AUC; comparison with containment is confounded because hard negatives were banded by containment |
| TF-IDF cosine | 0.852 | IDF over local corpus |
| **Containment ✓** | **0.792** | Selected — theoretically preferred for asymmetric lists |
| KL divergence (year) | 0.389 | Orthogonal temporal signal |

Source: `data/results/papermill/stage1_eval_all_pairs.parquet` (not distributed) + `02_stage1_bibliographic_overlap.ipynb`.

**Stage 2** (E5-large-v2 retrieval, sliding-window extension):

| Setting | R@1 | R@5 | Note |
|---------|-----|-----|------|
| Fake Papers (within-doc, 12,133 pairs) | 0.985 | 0.996 | Primary training-data domain |
| PAN 2025 (cross-doc, 50K positive pairs) | 0.554 | **0.873** | Equal thirds per obfuscation level |
| PaperMill (9 cross-doc pairs) | — | — | 86.3% of 985 candidates are sliding-window matches |

Source: `data/results/stage2/stage2_all_results.json`, `03_stage2_alignment.ipynb` (PAN cross-doc eval run on Databricks GPU cluster; result in DBFS).

**Stage 3** (Fake Papers test set, 12,340 pairs, 10.1% positive rate; training split 9.9%):

| Model | Val F1 | Test F1 | Rank-1 F1 | PR-AUC | Brier | Threshold | Best LR |
|-------|--------|---------|-----------|--------|-------|-----------|---------|
| BERT-base | 0.9875 | 0.9757 | 0.9781 | 0.9870 | 0.0083 | 0.79 | 2e-5 |
| RoBERTa-base | 0.9907 | 0.9795 | 0.9886 | 0.9930 | 0.0074 | 0.89 | 2e-5 |
| DeBERTa-v3-base | 0.9952 | 0.9818 | **0.9915** | 0.9937 | 0.0052 | 0.25 | 3e-5 |
| **ModernBERT-base ✓** | 0.9926 | **0.9819** | 0.9903 | **0.9944** | **0.0051** | **0.17** | **3e-5** |

ModernBERT-base selected (ties DeBERTa-v3 on test F1; leads on PR-AUC and Brier; smallest cross-domain drop).

**Stage 3 LLM baselines vs. ModernBERT:**

| Model | Setting | F1 (FP test, 10.1%) | F1 (PAN, 50%) |
|-------|---------|--------------|--------------|
| ModernBERT-base | fine-tuned | **0.982** | 0.973 |
| Claude Sonnet 4.6 | simple few-shot | 0.872 | 0.972 |
| Claude Haiku | simple few-shot | 0.819 | 0.977 |
| GPT-5.4 | few-shot | 0.860 | 0.962 |
| GPT-5.4-mini | few-shot | 0.620 | 0.943 |

Observation: the 11 pp LLM–PLM gap on Fake Papers (~10% positives) largely disappears on balanced PAN 2025. The two benchmarks also differ in domain, negative construction and paraphrasers, so the change cannot be attributed to prevalence alone. ModernBERT PAN F1 from `cross_dataset_pan2025_modernbert-base.json` (0.9729).

Source: `data/results/stage3/llm-fp-*.json`, `llm-pan-*.json`.

**Stage 4** (PaperMill, n=126 pairs, 16 pos + 110 neg, full-system eval):

| Strategy | PR-AUC | CI₉₅ | Note |
|----------|--------|------|------|
| Stage 1 containment only | 0.792 | — | Baseline |
| Stage 4 top-10 mean only | 0.605 | [0.379, 0.816] | Semantic only; worse than Stage 1 alone |
| **Fusion: top-10 + S1 (α=0.3) ✓** | **0.856** | **[0.686, 0.987]** | Selected; +6.4 pp vs S1, +25.1 pp vs S4 |
| PAN 2025 e2e (top-3 / top-5, 2000 pairs) | 0.879 / 0.879 | [0.834, 0.916] / [0.836, 0.916] | Cross-domain end-to-end; top-3 and top-5 tied at 3 d.p. (0.8793 vs 0.8792) |
| Stage 3 passage-level PR-AUC on PAN gold pairs (447,400) | 0.991 | — | Not a document-level oracle on the 2,000-pair sample; the gap to 0.879 suggests, but does not measure, retrieval loss |

Source: `data/results/papermill/papermill_stage4_full_eval.json`, `data/results/stage4/pan2025_e2e_v2_results.json`, `05_stage4_aggregation.ipynb`.
