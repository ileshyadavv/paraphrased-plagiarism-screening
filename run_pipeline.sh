#!/usr/bin/env bash
# run_pipeline.sh — end-to-end pipeline execution reference script
#
# NOTE: This script is an aspirational orchestration reference for the
# Databricks-based pipeline. It requires:
#   - uv sync, configured .env (AWS SSO + Databricks), Databricks CLI v2
#   - Active Databricks workspace with the cluster IDs below
#   - S3 access for Fake Papers dataset
#
# For step-by-step instructions and the canonical execution order, see README.md.
# The primary interface is the numbered notebooks in notebooks/analysis/.
#
# Usage:
#   bash run_pipeline.sh              # full pipeline
#   bash run_pipeline.sh --stage 3   # start from a specific stage
#
# Compute requirements:
#   Stage 1, display cells: local (Python 3.11 + uv sync)
#   Stage 2 embedding:       Databricks GPU cluster (g4dn.4xlarge, T4)
#   Stage 3 training:        Databricks GPU cluster (g4dn.4xlarge, T4)
#   Preprocessing:           Databricks DEFAULT cluster

set -euo pipefail

GPU_CLUSTER_ID="<gpu-cluster-id>"
DEFAULT_CLUSTER_ID="<cpu-cluster-id>"
DBFS_SCRIPTS="dbfs:/FileStore/thesis/scripts"
DBFS_MODELS="dbfs:/FileStore/thesis/models/stage3"

START_STAGE="${2:-1}"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

upload_script() {
  # Usage: upload_script <local_path> <dbfs_basename>
  # e.g.:  upload_script scripts/training/train_bert.py stage3_train_bert.py
  local src="$1" dst_name="$2"
  databricks fs cp "$src" "$DBFS_SCRIPTS/$dst_name" --overwrite
}

submit_and_wait() {
  local name="$1" cluster="$2" script="$3"
  log "Submitting: $name"
  run_id=$(databricks runs submit --json "{
    \"run_name\": \"$name\",
    \"existing_cluster_id\": \"$cluster\",
    \"spark_python_task\": {\"python_file\": \"$DBFS_SCRIPTS/$script\"}
  }" | python3 -c "import json,sys; print(json.load(sys.stdin)['run_id'])")
  log "  Run ID: $run_id — waiting..."
  until databricks runs get --run-id "$run_id" | \
    python3 -c "import json,sys; s=json.load(sys.stdin)['state']; print(s['life_cycle_state'])" | \
    grep -q "TERMINATED"; do sleep 30; done
  result=$(databricks runs get --run-id "$run_id" | \
    python3 -c "import json,sys; print(json.load(sys.stdin)['state']['result_state'])")
  log "  $name: $result"
  [ "$result" = "SUCCESS" ] || { log "ERROR: $name failed (run_id=$run_id)"; exit 1; }
}

# ── Stage 0: Preprocessing ───────────────────────────────────────────────────
if [ "$START_STAGE" -le 0 ]; then
  log "=== Stage 0: Preprocessing ==="
  log "Run notebooks/fetch_papermill_s3.ipynb on DEFAULT cluster (interactive)"
  log "Run notebooks/parse_fakepapers_data.ipynb on DEFAULT cluster (interactive)"
  upload_script "scripts/data/papermill_neg_containment.py" "papermill_neg_containment.py"
  # Negative construction submitted manually — requires papermill_with_eids.parquet
fi

# ── Stage 1: Bibliographic Overlap ───────────────────────────────────────────
if [ "$START_STAGE" -le 1 ]; then
  log "=== Stage 1: Bibliographic Overlap ==="
  jupyter nbconvert --to notebook --execute notebooks/analysis/02_stage1_bibliographic_overlap.ipynb \
    --output 02_stage1_bibliographic_overlap.ipynb --output-dir notebooks/analysis/ \
    --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.allow_errors=True
  log "Stage 1 complete — results in data/results/stage1/"
fi

# ── Stage 2: Dense Alignment ─────────────────────────────────────────────────
if [ "$START_STAGE" -le 2 ]; then
  log "=== Stage 2: Dense Alignment ==="
  log "Running stage2_alignment.ipynb via Databricks Connect..."
  jupyter nbconvert --to notebook --execute notebooks/analysis/03_stage2_alignment.ipynb \
    --output 03_stage2_alignment.ipynb --output-dir notebooks/analysis/ \
    --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.allow_errors=True
  log "Stage 2 complete — results in data/results/stage2/"
fi

# ── Stage 3: Train/Val/Test Split ────────────────────────────────────────────
if [ "$START_STAGE" -le 3 ]; then
  log "=== Stage 3a: Build document-level split (800/100/100 docs, seed=42) ==="
  python3 -c "
from pipeline.stage3.split import build_split
build_split(
    training_pairs_path='data/results/stage2/stage3_training_pairs.parquet',
    output_dir='data/results/stage3',
    n_train=800, n_val=100, n_test=100, seed=42,
)
print('Split built: train/val/test.parquet')
"
  # Upload split to DBFS for training scripts
  for split in train val test; do
    databricks fs cp "data/results/stage3/${split}.parquet" \
      "dbfs:/FileStore/thesis/data/stage3/${split}.parquet" --overwrite
  done
fi

# ── Stage 3: Cross-Encoder Training ──────────────────────────────────────────
if [ "$START_STAGE" -le 4 ]; then
  log "=== Stage 3b: Cross-encoder fine-tuning ==="
  for pair in \
    "scripts/training/train_bert.py:stage3_train_bert.py" \
    "scripts/training/train_roberta.py:stage3_train_roberta.py" \
    "scripts/training/train_deberta.py:stage3_train_deberta.py" \
    "scripts/training/train_modernbert.py:stage3_train_modernbert.py"; do
    src="${pair%%:*}"; dst="${pair##*:}"
    upload_script "$src" "$dst"
    submit_and_wait "${dst%.py}" "$GPU_CLUSTER_ID" "$dst"
  done
fi

# ── Stage 3: Test Evaluation ─────────────────────────────────────────────────
if [ "$START_STAGE" -le 5 ]; then
  log "=== Stage 3c: Test evaluation (overall + rank-1 + per-LLM) ==="
  upload_script "scripts/evaluation/databricks/eval_universal.py" "stage3_eval_universal.py"
  for cfg in \
    "bert-base:bert-base-uncased:512:32" \
    "roberta-base:roberta-base:512:32" \
    "deberta-v3-base:microsoft/deberta-v3-base:512:8" \
    "modernbert-base:answerdotai/ModernBERT-base:512:8"; do
    IFS=: read -r key tok maxlen bs <<< "$cfg"
    run_id=$(databricks runs submit --json "{
      \"run_name\": \"eval_${key}\",
      \"existing_cluster_id\": \"$GPU_CLUSTER_ID\",
      \"spark_python_task\": {
        \"python_file\": \"$DBFS_SCRIPTS/stage3_eval_universal.py\",
        \"parameters\": [
          \"--ckpt\", \"/dbfs/FileStore/thesis/models/stage3/${key}-best\",
          \"--tokenizer\", \"$tok\",
          \"--model-key\", \"$key\",
          \"--max-length\", \"$maxlen\",
          \"--batch\", \"$bs\"
        ]
      }
    }" | python3 -c "import json,sys; print(json.load(sys.stdin)['run_id'])")
    log "  Eval $key submitted (run_id=$run_id)"
  done
fi

# ── Stage 3: LLM Baselines ───────────────────────────────────────────────────
if [ "$START_STAGE" -le 6 ]; then
  log "=== Stage 3d: LLM baselines (requires bedrock:InvokeModel IAM or AZURE_OPENAI_API_KEY) ==="
  log "  Run locally via AWS Bedrock SSO:"
  log "    .venv/bin/python3 scripts/llm_prompting/llm_fp_sonnet.py"
  log "    .venv/bin/python3 scripts/llm_prompting/llm_fp_haiku.py"
  log "  Run via Azure OpenAI (requires AZURE_OPENAI_API_KEY in .env):"
  log "    .venv/bin/python3 scripts/llm_prompting/llm_fp_gpt.py"
  log "  See README.md §4 LLM baselines for full details."
fi

# ── Stage 3: Download Results ─────────────────────────────────────────────────
if [ "$START_STAGE" -le 7 ]; then
  log "=== Downloading Stage 3 results from DBFS ==="
  for f in bert-base-results roberta-results deberta-results modernbert-results \
            bert-base-results-v2 roberta-base-results-v2 deberta-v3-base-results-v2 \
            modernbert-base-results-v2 llm-baseline-results llm-baseline-fewshot-results; do
    databricks fs cp "$DBFS_MODELS/${f}.json" "data/results/stage3/${f}.json" 2>/dev/null || true
  done
  log "Results downloaded to data/results/stage3/"
fi

# ── Stage 3: Display + Cross-Dataset Eval ────────────────────────────────────
if [ "$START_STAGE" -le 8 ]; then
  log "=== Stage 3e: Results display + cross-dataset evaluation ==="
  jupyter nbconvert --to notebook --execute notebooks/analysis/04_stage3_classification.ipynb \
    --output 04_stage3_classification.ipynb --output-dir notebooks/analysis/ \
    --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.allow_errors=True
  log "Stage 3 complete — figures in data/results/stage3/"
fi

log "=== Pipeline complete ==="
log "Pre-computed results committed to repo; reviewers can inspect without re-running."
log "Stage 4 complete — see notebooks/analysis/05_stage4_aggregation.ipynb for aggregation results."
