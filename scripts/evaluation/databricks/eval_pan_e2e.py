"""
PAN 2025 — Modular End-to-End Pipeline Evaluation (Databricks GPU).

Three phases, each checkpointed independently — true resume on restart.
Run on Databricks GPU cluster (T4, single-node).

Phase 1 — Stage 2 alignment:
  For each of ~7,976 doc pairs, chunk both docs, embed with E5-large-v2,
  find top-K aligned (suspicious, source) excerpt pairs.
  Output: pan_e2e_phase1_aligned.parquet
  Checkpoint: pan_e2e_phase1_checkpoint.json   (pairs done + batch file list)

Phase 2 — Stage 3 scoring:
  Batch-score all aligned pairs with ModernBERT-base cross-encoder.
  Output: pan_e2e_phase2_scored.parquet

Phase 3 — Stage 4 aggregation + PR-AUC:
  Max-pool Stage 3 scores per doc pair → document risk score R.
  Compute PR-AUC, save results JSON.
  Output: pan2025_e2e_v2_results.json

Prerequisite: pan2025_docs.parquet and pan2025_val_pairs.parquet on DBFS.
              ModernBERT-best checkpoint on DBFS.
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.49,<5.0", "sentence-transformers>=2.7",
    "scikit-learn>=1.4", "polars>=1.0", "-q"])

import json, os, glob
import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from sklearn.metrics import average_precision_score, f1_score

# ── Paths ─────────────────────────────────────────────────────────────────────
DOCS_PATH    = "/dbfs/FileStore/thesis/data/stage3/pan2025_docs.parquet"
PAIRS_PATH   = "/dbfs/FileStore/thesis/data/stage3/pan2025_val_pairs.parquet"
CKPT_DIR     = "/dbfs/FileStore/thesis/models/stage3/modernbert-best"
OUT_DIR      = "/dbfs/FileStore/thesis/models/stage4"
ALIGNED_PATH  = f"{OUT_DIR}/pan_e2e_phase1_aligned.parquet"
ALIGNED_CKPT  = f"{OUT_DIR}/pan_e2e_phase1_checkpoint.json"
SCORED_PATH   = f"{OUT_DIR}/pan_e2e_phase2_scored.parquet"
PHASE2_CKPT   = f"{OUT_DIR}/pan_e2e_phase2_checkpoint.json"   # scores so far
RESULTS_PATH  = f"{OUT_DIR}/pan2025_e2e_v2_results.json"

# ── Hyperparameters ───────────────────────────────────────────────────────────
TOP_K       = 5
CHUNK_SIZE  = 500
STRIDE      = 250
MIN_PARA    = 100
E5_BATCH    = 64    # safe with fp16 on T4; 4x fewer batches than E5_BATCH=16
MB_BATCH    = 128   # 4x larger than before; safe at MAX_LENGTH=512 on T4 fp32
MAX_LENGTH  = 512
SAVE_EVERY  = 500   # flush more often now that rows accumulate faster
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
N_PAIRS_MAX = 2000  # stratified sample: ~100 pos/obfuscation-level + ~1,700 neg

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {DEVICE} | TOP_K={TOP_K} | CHUNK_SIZE={CHUNK_SIZE}")


def chunk_text(text):
    chunks = []
    for i in range(0, max(1, len(text) - CHUNK_SIZE + 1), STRIDE):
        c = text[i:i + CHUNK_SIZE].strip()
        if len(c) >= MIN_PARA:
            chunks.append(c)
    if not chunks and len(text) >= MIN_PARA:
        chunks.append(text[:CHUNK_SIZE].strip())
    return chunks


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — Stage 2 alignment
# ═══════════════════════════════════════════════════════════════════════════════
if os.path.exists(ALIGNED_PATH):
    print(f"\nPhase 1 already complete — loading {ALIGNED_PATH}")
    aligned_df = pl.read_parquet(ALIGNED_PATH)
    print(f"  Aligned pairs: {len(aligned_df):,}")
else:
    print("\n=== PHASE 1: Stage 2 alignment ===")

    print("Loading documents...")
    docs_df = pl.read_parquet(DOCS_PATH)
    doc_map = {row["doc_id"]: row["text"] for row in docs_df.iter_rows(named=True)}
    print(f"  Loaded {len(doc_map):,} documents")

    print("Deriving document-level labels from excerpt pairs...")
    pairs_df = pl.read_parquet(PAIRS_PATH)
    doc_labels = (
        pairs_df
        .group_by(["susp_doc_id", "src_doc_id"])
        .agg(pl.col("label").max().alias("doc_label"))
        .sort("susp_doc_id")
    )
    if N_PAIRS_MAX and len(doc_labels) > N_PAIRS_MAX:
        # Stratified sampling: ~100 positive doc pairs per obfuscation level
        # (simple / medium / hard), then fill remainder with negative doc pairs.
        # Obfuscation is an excerpt-level attribute; assign each positive doc pair
        # the obfuscation level of its most-common positive excerpt.
        obf_per_doc = (
            pairs_df.filter(pl.col("label") == 1)
            .group_by(["susp_doc_id", "src_doc_id", "obfuscation"])
            .agg(pl.len().alias("cnt"))
            .sort("cnt", descending=True)
            .group_by(["susp_doc_id", "src_doc_id"])
            .agg(pl.col("obfuscation").first().alias("dominant_obf"))
        )
        doc_pos = (
            doc_labels.filter(pl.col("doc_label") == 1)
            .join(obf_per_doc, on=["susp_doc_id", "src_doc_id"], how="left")
        )
        doc_neg = doc_labels.filter(pl.col("doc_label") == 0)

        obf_levels  = sorted(doc_pos["dominant_obf"].drop_nulls().unique().to_list())
        n_per_level = 100
        pos_parts = [
            doc_pos.filter(pl.col("dominant_obf") == obf)
                   .sample(n=min(n_per_level,
                                 doc_pos.filter(pl.col("dominant_obf") == obf).height),
                           seed=42)
            for obf in obf_levels
        ]
        sampled_pos = pl.concat(pos_parts).drop("dominant_obf")
        n_neg_target = N_PAIRS_MAX - len(sampled_pos)
        sampled_neg  = doc_neg.sample(n=min(n_neg_target, len(doc_neg)), seed=42)
        doc_labels = pl.concat([sampled_pos, sampled_neg]).sample(
            fraction=1.0, shuffle=True, seed=42
        )
        print(f"  Stratified sample: {len(doc_labels):,} doc pairs "
              f"(pos={len(sampled_pos)} across {obf_levels}, neg={len(sampled_neg)})")
    n_pairs = len(doc_labels)
    n_pos   = int((doc_labels["doc_label"] == 1).sum())
    print(f"  Doc pairs: {n_pairs:,}  pos={n_pos}  neg={n_pairs - n_pos}")
    del pairs_df

    print("Loading E5-large-v2...")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    e5 = SentenceTransformer("intfloat/e5-large-v2", device=DEVICE)
    if DEVICE == "cuda":
        e5.half()

    # ── Pre-embed ALL unique docs in mega-batches (avoids per-pair embed calls) ──
    # Key optimisation: same document may appear in multiple pairs.
    # Embed each unique doc once; main loop is then pure matrix multiplication.

    def _collect_and_embed(doc_ids, prefix, with_sliding_window=False):
        """Chunk all docs, embed all chunks in one batch, return (chunks_map, embs_map)."""
        records = []       # (doc_id, chunk_text)
        chunks_map = {}
        for doc_id in doc_ids:
            text = doc_map.get(doc_id, "")
            if not text:
                chunks_map[doc_id] = []
                continue
            chunks = chunk_text(text)
            if not chunks:
                chunks_map[doc_id] = []
                continue
            all_chunks = list(chunks)
            if with_sliding_window and len(chunks) > 1:
                sw_texts = [chunks[j] + " " + chunks[j+1] for j in range(len(chunks)-1)]
                all_chunks += sw_texts
            chunks_map[doc_id] = all_chunks
            for c in all_chunks:
                records.append((doc_id, c))
        if not records:
            return chunks_map, {}
        all_texts = [f"{prefix}: {r[1]}" for r in records]
        print(f"  Bulk-embedding {len(all_texts):,} chunks "
              f"from {len(doc_ids):,} unique {prefix} docs...")
        all_embs = e5.encode(all_texts, batch_size=E5_BATCH, show_progress_bar=True,
                             normalize_embeddings=True, convert_to_numpy=True)
        embs_map = {}
        pos = 0
        for doc_id in doc_ids:
            n = len(chunks_map.get(doc_id, []))
            if n == 0:
                embs_map[doc_id] = np.zeros((0, all_embs.shape[1]), dtype=np.float32)
            else:
                embs_map[doc_id] = all_embs[pos:pos+n]
                pos += n
        return chunks_map, embs_map

    unique_susp = doc_labels["susp_doc_id"].unique().to_list()
    unique_src  = doc_labels["src_doc_id"].unique().to_list()
    print(f"  Unique susp docs: {len(unique_susp):,}  unique src docs: {len(unique_src):,}")

    susp_chunks_map, susp_embs_map = _collect_and_embed(unique_susp, "query",   with_sliding_window=False)
    src_chunks_map,  src_embs_map  = _collect_and_embed(unique_src,  "passage", with_sliding_window=True)
    print("  Pre-embedding complete. Starting pair loop (matrix multiply only)...")

    # Resume: load checkpoint to know which batch files already exist
    start_pair  = 0
    batch_files = []
    if os.path.exists(ALIGNED_CKPT):
        with open(ALIGNED_CKPT) as f:
            ckpt = json.load(f)
        start_pair  = ckpt["pairs_done"]
        batch_files = ckpt.get("batch_files", [])
        print(f"  Resuming from pair {start_pair:,} / {n_pairs:,}  "
              f"({len(batch_files)} batches already on disk)")
    else:
        print("  Starting fresh")

    batch_rows      = []
    rows_since_save = 0

    for pair_i, row in enumerate(doc_labels.iter_rows(named=True)):
        if pair_i < start_pair:
            continue

        susp_id = row["susp_doc_id"]
        src_id  = row["src_doc_id"]
        label   = int(row["doc_label"])

        susp_chunks    = susp_chunks_map.get(susp_id, [])
        src_chunks_ext = src_chunks_map.get(src_id, [])
        emb_q          = susp_embs_map.get(susp_id)
        emb_s_ext      = src_embs_map.get(src_id)

        if not susp_chunks or not src_chunks_ext:
            continue
        if emb_q is None or emb_s_ext is None or len(emb_s_ext) == 0:
            continue

        sims = emb_q @ emb_s_ext.T  # (n_susp_chunks, n_src_chunks_ext)
        for qi in range(len(susp_chunks)):
            for si in np.argsort(sims[qi])[::-1][:TOP_K]:
                batch_rows.append({
                    "pair_idx":    pair_i,
                    "susp_doc_id": susp_id,
                    "src_doc_id":  src_id,
                    "doc_label":   label,
                    "query_text":  susp_chunks[qi],
                    "source_text": src_chunks_ext[int(si)],
                    "e5_sim":      round(float(sims[qi, si]), 4),
                })
        rows_since_save += 1

        if pair_i % 200 == 0:
            print(f"  {pair_i:,}/{n_pairs:,}  batch_rows={len(batch_rows):,}  "
                  f"batch_files={len(batch_files)}")

        if rows_since_save >= SAVE_EVERY:
            batch_path = f"{ALIGNED_PATH}.batch_{pair_i:05d}.parquet"
            pl.DataFrame(batch_rows).write_parquet(batch_path)
            batch_files.append(batch_path)
            with open(ALIGNED_CKPT, "w") as f:
                json.dump({"pairs_done": pair_i + 1, "batch_files": batch_files}, f)
            batch_rows      = []
            rows_since_save = 0

    # Flush final partial batch
    if batch_rows:
        batch_path = f"{ALIGNED_PATH}.batch_final.parquet"
        pl.DataFrame(batch_rows).write_parquet(batch_path)
        batch_files.append(batch_path)

    # Concatenate all batch files → single aligned parquet
    print(f"\nConcatenating {len(batch_files)} batch files...")
    aligned_df = pl.concat([pl.read_parquet(p) for p in batch_files])
    aligned_df.write_parquet(ALIGNED_PATH)
    for p in batch_files:
        os.remove(p)
    if os.path.exists(ALIGNED_CKPT):
        os.remove(ALIGNED_CKPT)

    print(f"Phase 1 complete: {len(aligned_df):,} aligned pairs → {ALIGNED_PATH}")
    del e5, doc_map, batch_rows
    torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — Stage 3 scoring
# ═══════════════════════════════════════════════════════════════════════════════
if os.path.exists(SCORED_PATH):
    print(f"\nPhase 2 already complete — loading {SCORED_PATH}")
    scored_df = pl.read_parquet(SCORED_PATH)
    print(f"  Scored pairs: {len(scored_df):,}")
else:
    print("\n=== PHASE 2: Stage 3 scoring (ModernBERT) ===")

    print(f"Loading ModernBERT from {CKPT_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
    mb_model  = (
        AutoModelForSequenceClassification
        .from_pretrained(CKPT_DIR, attn_implementation="eager")
        .eval().to(DEVICE)
    )
    print(f"  Loaded | MB_BATCH={MB_BATCH} | MAX_LENGTH={MAX_LENGTH}")

    texts_q   = aligned_df["query_text"].to_list()
    texts_s   = aligned_df["source_text"].to_list()
    n_total   = len(texts_q)

    # Resume from checkpoint if available
    start_i   = 0
    all_probs = []
    if os.path.exists(PHASE2_CKPT):
        with open(PHASE2_CKPT) as f:
            ckpt = json.load(f)
        start_i   = ckpt["scored_through"]
        all_probs = np.load(ckpt["scores_npy"]).tolist()
        print(f"  Resuming Phase 2 from {start_i:,} / {n_total:,}")
    else:
        print(f"  Starting Phase 2 from scratch. {n_total:,} pairs to score.")

    CKPT_EVERY   = 200_000
    since_ckpt   = 0
    SCORES_NPY   = f"{OUT_DIR}/pan_e2e_phase2_scores_partial.npy"

    for i in range(start_i, n_total, MB_BATCH):
        enc = tokenizer(
            texts_q[i:i + MB_BATCH], texts_s[i:i + MB_BATCH],
            truncation=True, max_length=MAX_LENGTH,
            padding=True, return_tensors="pt",
        ).to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(mb_model(**enc).logits.float(), dim=-1)[:, 1]
        batch_probs = probs.cpu().numpy().tolist()
        all_probs.extend(batch_probs)
        since_ckpt += len(batch_probs)

        if since_ckpt >= CKPT_EVERY:
            np.save(SCORES_NPY, np.array(all_probs, dtype=np.float32))
            with open(PHASE2_CKPT, "w") as f:
                json.dump({"scored_through": len(all_probs), "scores_npy": SCORES_NPY}, f)
            since_ckpt = 0
            print(f"  Checkpoint: {len(all_probs):,}/{n_total:,} scored → {SCORES_NPY}")

        if len(all_probs) % 200000 < MB_BATCH:
            print(f"  {len(all_probs):,}/{n_total:,}  scored")

    scored_df = aligned_df.with_columns(
        pl.Series("mb_score", all_probs, dtype=pl.Float32)
    )
    scored_df.write_parquet(SCORED_PATH)
    print(f"\nPhase 2 complete: {len(scored_df):,} pairs scored → {SCORED_PATH}")
    del mb_model, tokenizer, all_probs
    torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — Stage 4 aggregation + PR-AUC
# ═══════════════════════════════════════════════════════════════════════════════
print("\n=== PHASE 3: Stage 4 aggregation ===")

def agg_attention(scores: np.ndarray) -> float:
    s = np.array(scores, dtype=float)
    w = np.exp(s - s.max())
    w /= w.sum()
    return float(np.dot(w, s))

doc_scores = (
    scored_df
    .group_by(["pair_idx", "susp_doc_id", "src_doc_id", "doc_label"])
    .agg([
        pl.col("mb_score").max().alias("stage4_max"),
        pl.col("mb_score").mean().alias("stage4_mean"),
        pl.col("mb_score").top_k(3).mean().alias("stage4_top3"),
        pl.col("mb_score").top_k(5).mean().alias("stage4_top5"),
        pl.col("mb_score").top_k(10).mean().alias("stage4_top10"),
        pl.col("mb_score").sort(descending=True).alias("stage4_all_sorted"),
    ])
    .sort("pair_idx")
)

# Attention-MIL (no training — softmax self-weighting over s_ij)
attn_scores = [
    agg_attention(row) for row in doc_scores["stage4_all_sorted"].to_list()
]
doc_scores = doc_scores.with_columns(
    pl.Series("stage4_attn", attn_scores, dtype=pl.Float32)
)

y_true = doc_scores["doc_label"].to_numpy()

# ── Statistical helpers ────────────────────────────────────────────────────────
# PAN has ~7,976 doc pairs so CIs are tight, but reported for methodological
# consistency with Stage 3 and PaperMill evaluations.
_RNG_E2E = np.random.RandomState(42)

def _bootstrap_prauc(y_true, y_score, n_boot=1000):
    aucs, n = [], len(y_true)
    for _ in range(n_boot):
        idx = _RNG_E2E.randint(0, n, n)
        yt, ys = y_true[idx], y_score[idx]
        if 0 < yt.sum() < len(yt):
            aucs.append(average_precision_score(yt, ys))
    aucs = np.array(aucs)
    return (round(float(np.percentile(aucs, 2.5)), 4),
            round(float(np.percentile(aucs, 97.5)), 4))

def _best_f1(y_true, y_score):
    """Optimal macro-F1 via threshold sweep (99 points). Returns (f1, threshold)."""
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0.01, 0.99, 99):
        f = f1_score(y_true, (y_score >= t).astype(int), average="macro", zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return round(best_f1, 4), round(best_t, 2)

def _precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Precision@k for triage ranking."""
    sorted_idx = np.argsort(y_score)[::-1]
    return round(float(y_true[sorted_idx[:k]].sum() / k), 4)

def _ece(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> float:
    """ECE with uniform probability bins. n_bins=10 for PAN (n≈7,976, adequate power)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_score >= lo) & (y_score <= hi if i == n_bins - 1 else y_score < hi)
        if mask.sum() == 0:
            continue
        bin_conf = float(y_score[mask].mean())
        bin_acc  = float(y_true[mask].astype(float).mean())
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return round(float(ece), 4)

def _strat_metrics(y_true, y_score):
    pr = float(average_precision_score(y_true, y_score))
    ci = _bootstrap_prauc(y_true, y_score)
    bf, bt = _best_f1(y_true, y_score)
    brier  = float(np.mean((y_score - y_true.astype(float)) ** 2))
    ece    = _ece(y_true, y_score)
    p_at_k = {"p@5":  _precision_at_k(y_true, y_score,  5),
              "p@10": _precision_at_k(y_true, y_score, 10),
              "p@20": _precision_at_k(y_true, y_score, 20)}
    return {"pr_auc": round(pr, 4), "pr_auc_ci95": list(ci),
            "best_f1": bf, "best_threshold": bt, "brier": round(brier, 4),
            "ece": ece, "p_at_k": p_at_k}

strategies_e2e = {
    "max_pool":  doc_scores["stage4_max"].to_numpy(),
    "mean_pool": doc_scores["stage4_mean"].to_numpy(),
    "top3_pool": doc_scores["stage4_top3"].to_numpy(),
    "top5_pool": doc_scores["stage4_top5"].to_numpy(),
    "top10_pool":doc_scores["stage4_top10"].to_numpy(),
    "attn_mil":  doc_scores["stage4_attn"].to_numpy(),
}

per_strategy = {name: _strat_metrics(y_true, scores)
                for name, scores in strategies_e2e.items()}

# Keep flat PR-AUC keys for backward compatibility
pr_auc_max   = per_strategy["max_pool"]["pr_auc"]
pr_auc_mean  = per_strategy["mean_pool"]["pr_auc"]
pr_auc_top3  = per_strategy["top3_pool"]["pr_auc"]
pr_auc_top5  = per_strategy["top5_pool"]["pr_auc"]
pr_auc_top10 = per_strategy["top10_pool"]["pr_auc"]
pr_auc_attn  = per_strategy["attn_mil"]["pr_auc"]

# ORACLE_PR_AUC: Stage 3 ModernBERT on ground-truth PAN excerpt pairs (447K val set).
# Source: eval_stage3_pan2025_oracle.py. Verify after PAN-model training completes.
ORACLE_PR_AUC = 0.9913

print(f"\n=== PAN 2025 E2E Results (Stage 2+3+4) ===")
for name, m in per_strategy.items():
    print(f"  {name:<12}  PR-AUC={m['pr_auc']:.4f} CI={m['pr_auc_ci95']}  "
          f"F1={m['best_f1']:.4f} @t={m['best_threshold']}  Brier={m['brier']:.4f}")
print(f"Oracle PR-AUC (Stage 3, ground-truth pairs): {ORACLE_PR_AUC}")
print(f"Stage 2 bottleneck (oracle - max e2e): {ORACLE_PR_AUC - pr_auc_max:.3f} PR-AUC pts")
print(f"n_doc_pairs={len(y_true)}  pos={int(y_true.sum())}  neg={int((y_true==0).sum())}")

results = {
    # Flat keys kept for backward compatibility
    "pr_auc_max_pool":    pr_auc_max,
    "pr_auc_mean_pool":   pr_auc_mean,
    "pr_auc_top3_pool":   pr_auc_top3,
    "pr_auc_top5_pool":   pr_auc_top5,
    "pr_auc_top10_pool":  pr_auc_top10,
    "pr_auc_attn_mil":    pr_auc_attn,
    # Full per-strategy metrics (PR-AUC + CI + best F1 + Brier)
    "per_strategy":       per_strategy,
    "oracle_pr_auc":      ORACLE_PR_AUC,
    "stage2_bottleneck":  round(ORACLE_PR_AUC - pr_auc_max, 4),
    "n_doc_pairs":        int(len(y_true)),
    "n_doc_pairs_full":   7976,
    "n_pos":              int(y_true.sum()),
    "n_neg":              int((y_true == 0).sum()),
    "subsample_strategy": f"stratified obfuscation-level (~100 pos/level) + neg fill, N_PAIRS_MAX={N_PAIRS_MAX}" if N_PAIRS_MAX else "full dataset",
    "top_k":              TOP_K,
    "chunk_size":         CHUNK_SIZE,
    "stride":             STRIDE,
    "model":              CKPT_DIR,
    "note": (
        "True end-to-end: Stage 2 E5 alignment (no oracle) + Stage 3 ModernBERT "
        "+ Stage 4 aggregation. Six strategies: max, mean, top-3/5/10, attention-MIL. "
        "Bootstrap CI₉₅ (n=1000, seed=42). Best F1 via threshold sweep [0.01,0.99]. "
        "Brier = mean squared error of doc-level scores vs binary labels. "
        "ECE = expected calibration error (10 uniform bins). "
        "P@k = precision at k for editorial triage ranking (k=5,10,20). "
        "Platt scaling not applied: PAN val set serves as both calibration and eval set — "
        "in-sample calibration would yield optimistic ECE. Brier + ECE reported instead. "
        "Stage 2 bottleneck = oracle PR-AUC minus e2e max-pool PR-AUC."
    ),
}
with open(RESULTS_PATH, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved → {RESULTS_PATH}")
print("Done.")
