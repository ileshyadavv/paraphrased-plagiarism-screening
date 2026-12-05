"""
Stage 2 retrieval evaluation on the full PAN 2025 validation set.

Measures R@K for E5-large-v2 on all 7,976 document pairs (not just the
50-doc spot-check used for the Table 4 preliminary estimate).

For each positive excerpt pair (query_text, source_text):
  1. Chunk the full source document (CHUNK_SIZE=500, STRIDE=250)
  2. Add sliding-window averaged pairs
  3. Identify the oracle chunk: the source chunk most similar to source_text
  4. Embed query_text and retrieve top-K from source chunks
  5. Check whether the oracle chunk appears in top-K

Reports R@1/3/5/10 overall + per-LLM + per-obfuscation level.

Prerequisites (already on DBFS):
  /dbfs/FileStore/thesis/data/stage3/pan2025_docs.parquet
  /dbfs/FileStore/thesis/data/stage3/pan2025_val_pairs.parquet

Output:
  /dbfs/FileStore/thesis/models/stage2/pan2025_stage2_full_results.json

Checkpoints (auto-saved, allow resume on crash):
  /dbfs/FileStore/thesis/models/stage2/ckpt_src_embs.npy
  /dbfs/FileStore/thesis/models/stage2/ckpt_src_index.json
  /dbfs/FileStore/thesis/models/stage2/ckpt_query_embs.npy
  /dbfs/FileStore/thesis/models/stage2/ckpt_query_texts.json
  /dbfs/FileStore/thesis/models/stage2/ckpt_oracle_embs.npy
  /dbfs/FileStore/thesis/models/stage2/ckpt_oracle_texts.json
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "sentence-transformers>=2.7", "polars>=1.0", "-q"])

import json, os
import numpy as np
import polars as pl
import torch
from sentence_transformers import SentenceTransformer

DOCS_PATH  = "/dbfs/FileStore/thesis/data/stage3/pan2025_docs.parquet"
PAIRS_PATH = "/dbfs/FileStore/thesis/data/stage3/pan2025_val_pairs.parquet"
OUT_PATH   = "/dbfs/FileStore/thesis/models/stage2/pan2025_stage2_full_results.json"

CKPT_DIR   = "/dbfs/FileStore/thesis/models/stage2/"
SRC_EMBS_CKPT    = f"{CKPT_DIR}ckpt_src_embs.npy"
SRC_INDEX_CKPT   = f"{CKPT_DIR}ckpt_src_index.json"
QUERY_EMBS_CKPT  = f"{CKPT_DIR}ckpt_query_embs.npy"
QUERY_TEXTS_CKPT = f"{CKPT_DIR}ckpt_query_texts.json"
ORACLE_EMBS_CKPT = f"{CKPT_DIR}ckpt_oracle_embs.npy"
ORACLE_TEXTS_CKPT= f"{CKPT_DIR}ckpt_oracle_texts.json"

CHUNK_SIZE  = 500
STRIDE      = 250
MIN_PARA    = 100
TOP_K       = 10
E5_BATCH       = 64   # safe with fp16 on T4; 4x fewer batches than E5_BATCH=16
DOC_GROUP_SIZE = 200  # save a partial checkpoint after every 200 source docs
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
N_PAIRS_MAX = 50000  # stratified by obfuscation level (equal thirds: ~16,667/level)

os.makedirs(CKPT_DIR, exist_ok=True)
print(f"Device: {DEVICE}  chunk_size={CHUNK_SIZE}  stride={STRIDE}  E5_BATCH={E5_BATCH}")


def chunk_text(text):
    chunks = []
    for i in range(0, max(1, len(text) - CHUNK_SIZE + 1), STRIDE):
        c = text[i:i + CHUNK_SIZE].strip()
        if len(c) >= MIN_PARA:
            chunks.append(c)
    if not chunks and len(text) >= MIN_PARA:
        chunks.append(text[:CHUNK_SIZE].strip())
    return chunks


def _save_embs_ckpt(embs_map, embs_path, index_path):
    """Save flat embedding array + doc_id→[start,length] index."""
    doc_ids = list(embs_map.keys())
    arrays = [embs_map[d] for d in doc_ids if len(embs_map[d]) > 0]
    flat = np.vstack(arrays).astype(np.float32) if arrays else np.zeros((0, 1024), np.float32)
    np.save(embs_path, flat)
    idx, pos = {}, 0
    for d in doc_ids:
        n = len(embs_map[d])
        idx[d] = [pos, n]
        pos += n
    with open(index_path, "w") as f:
        json.dump(idx, f)
    print(f"  Checkpoint saved: {len(doc_ids)} docs, {len(flat)} embeddings → {embs_path}")


def _load_embs_ckpt(embs_path, index_path):
    """Load flat embedding array and reconstruct embs_map."""
    flat = np.load(embs_path)
    with open(index_path) as f:
        idx = json.load(f)
    embs_map = {d: flat[s:s+n] for d, (s, n) in idx.items()}
    print(f"  Loaded checkpoint: {len(embs_map)} docs, {len(flat)} embeddings ← {embs_path}")
    return embs_map, set(idx.keys())


# Load E5 only if embedding checkpoints are incomplete
need_e5 = not (
    os.path.exists(SRC_EMBS_CKPT) and
    os.path.exists(QUERY_EMBS_CKPT) and
    os.path.exists(ORACLE_EMBS_CKPT)
)
if need_e5:
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    # Load directly onto the target device so encode() uses GPU.
    # CPU-first trick is not needed here: E5-large-v2 is ~1.3GB fp32, well within T4 VRAM.
    # SentenceTransformer(device="cpu") sets _target_device="cpu" permanently, so
    # calling .half().to(DEVICE) after the fact moves weights but encode() still uses CPU.
    e5 = SentenceTransformer("intfloat/e5-large-v2", device=DEVICE)
    if DEVICE == "cuda":
        e5.half()
    print(f"E5-large-v2 loaded ({'fp16 on GPU' if DEVICE == 'cuda' else 'fp32 on CPU'})")
else:
    print("All embedding checkpoints found — skipping E5 load.")

# Load documents
print("Loading documents...")
docs_df = pl.read_parquet(DOCS_PATH)
doc_map = {r["doc_id"]: r["text"] for r in docs_df.iter_rows(named=True)}
print(f"  {len(doc_map):,} documents loaded")

# Load and stratify pairs
print("Loading oracle pairs...")
pairs_df = pl.read_parquet(PAIRS_PATH).filter(pl.col("label") == 1)
if N_PAIRS_MAX and len(pairs_df) > N_PAIRS_MAX:
    obf_levels = sorted(pairs_df["obfuscation"].unique().to_list())
    n_per_level = N_PAIRS_MAX // len(obf_levels)
    parts = [
        pairs_df.filter(pl.col("obfuscation") == obf)
                .sample(n=min(n_per_level, pairs_df.filter(pl.col("obfuscation") == obf).height), seed=42)
        for obf in obf_levels
    ]
    pairs_df = pl.concat(parts).sample(fraction=1.0, shuffle=True, seed=42)
    print(f"  Stratified sample: {len(pairs_df):,} pairs (~{n_per_level:,}/level across {obf_levels})")
print(f"  {len(pairs_df):,} positive pairs")

rows_list = pairs_df.to_dicts()


# ── Source document embeddings ──────────────────────────────────────────────
if os.path.exists(SRC_EMBS_CKPT) and os.path.exists(SRC_INDEX_CKPT):
    print("Loading source embeddings from checkpoint...")
    src_embs_map, ckpt_doc_ids = _load_embs_ckpt(SRC_EMBS_CKPT, SRC_INDEX_CKPT)
    # Rebuild chunks_map from doc_map (fast — no GPU needed)
    src_chunks_map = {}
    for doc_id in ckpt_doc_ids:
        text = doc_map.get(doc_id, "")
        chunks = chunk_text(text)
        all_chunks = list(chunks)
        if len(chunks) > 1:
            all_chunks += [chunks[j] + " " + chunks[j+1] for j in range(len(chunks)-1)]
        src_chunks_map[doc_id] = all_chunks
else:
    src_doc_ids = pairs_df["src_doc_id"].unique().to_list()
    print(f"Embedding {len(src_doc_ids):,} source documents in groups of {DOC_GROUP_SIZE}...")

    # Check for partial doc-group checkpoint (allows resume mid-embedding on crash)
    SRC_PARTIAL_CKPT = f"{CKPT_DIR}ckpt_src_partial.json"
    if os.path.exists(SRC_PARTIAL_CKPT):
        with open(SRC_PARTIAL_CKPT) as f:
            partial = json.load(f)
        done_ids = set(partial["done_doc_ids"])
        flat_done = np.load(partial["partial_npy"])
        idx_done  = partial["partial_index"]   # {doc_id: [start, n]}
        print(f"  Resuming from partial checkpoint: {len(done_ids)} docs already embedded.")
    else:
        done_ids, flat_done, idx_done = set(), None, {}

    src_chunks_map = {}
    all_doc_embs_flat = [] if flat_done is None else [flat_done]
    cur_pos = int(np.sum([v[1] for v in idx_done.values()])) if idx_done else 0

    remaining_ids = [d for d in src_doc_ids if d not in done_ids]
    for group_start in range(0, len(remaining_ids), DOC_GROUP_SIZE):
        group = remaining_ids[group_start:group_start + DOC_GROUP_SIZE]
        records = []
        for doc_id in group:
            text = doc_map.get(doc_id, "")
            if not text:
                src_chunks_map[doc_id] = []
                continue
            chunks = chunk_text(text)
            if not chunks:
                src_chunks_map[doc_id] = []
                continue
            all_chunks = list(chunks)
            if len(chunks) > 1:
                all_chunks += [chunks[j] + " " + chunks[j+1] for j in range(len(chunks)-1)]
            src_chunks_map[doc_id] = all_chunks
            for c in all_chunks:
                records.append((doc_id, c))

        if records:
            texts = [f"passage: {r[1]}" for r in records]
            grp_embs = e5.encode(texts, batch_size=E5_BATCH, show_progress_bar=False,
                                 normalize_embeddings=True, convert_to_numpy=True)
            # Build index entries for this group
            pos = cur_pos
            for doc_id in group:
                n = len(src_chunks_map.get(doc_id, []))
                idx_done[doc_id] = [pos, n]
                pos += n
            cur_pos = pos
            all_doc_embs_flat.append(grp_embs)

        for doc_id in group:
            done_ids.add(doc_id)

        # Save partial checkpoint after every group
        partial_npy = f"{CKPT_DIR}ckpt_src_partial_embs.npy"
        flat_so_far = np.vstack(all_doc_embs_flat).astype(np.float32) if all_doc_embs_flat else np.zeros((0,1024),np.float32)
        np.save(partial_npy, flat_so_far)
        with open(SRC_PARTIAL_CKPT, "w") as f:
            json.dump({"done_doc_ids": list(done_ids), "partial_npy": partial_npy,
                       "partial_index": idx_done}, f)
        n_done = group_start + len(group) + len(src_doc_ids) - len(remaining_ids)
        print(f"  Group done: {n_done}/{len(src_doc_ids)} docs embedded | {flat_so_far.shape[0]:,} embeddings total")

    # Rebuild chunks_map for any docs already embedded before this run
    for doc_id in done_ids - set(src_chunks_map.keys()):
        text = doc_map.get(doc_id, "")
        chunks = chunk_text(text)
        all_chunks = list(chunks)
        if len(chunks) > 1:
            all_chunks += [chunks[j] + " " + chunks[j+1] for j in range(len(chunks)-1)]
        src_chunks_map[doc_id] = all_chunks

    flat_final = np.vstack(all_doc_embs_flat).astype(np.float32) if all_doc_embs_flat else np.zeros((0,1024),np.float32)
    src_embs_map = {d: flat_final[s:s+n] for d, (s, n) in idx_done.items()}
    _save_embs_ckpt(src_embs_map, SRC_EMBS_CKPT, SRC_INDEX_CKPT)
    print(f"Done embedding {len(src_doc_ids):,} source documents.")


# ── Query text embeddings ───────────────────────────────────────────────────
if os.path.exists(QUERY_EMBS_CKPT) and os.path.exists(QUERY_TEXTS_CKPT):
    print("Loading query embeddings from checkpoint...")
    with open(QUERY_TEXTS_CKPT) as f:
        unique_qtexts = json.load(f)
    q_all_embs = np.load(QUERY_EMBS_CKPT)
    qtext_emb = {t: e for t, e in zip(unique_qtexts, q_all_embs)}
    print(f"  Loaded {len(qtext_emb):,} query embeddings.")
else:
    unique_qtexts = list({r["query_text"] for r in rows_list})
    print(f"Embedding {len(unique_qtexts):,} unique query texts...")
    q_all_embs = e5.encode([f"query: {t}" for t in unique_qtexts], batch_size=E5_BATCH,
                            show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)
    qtext_emb = {t: e for t, e in zip(unique_qtexts, q_all_embs)}
    np.save(QUERY_EMBS_CKPT, q_all_embs)
    with open(QUERY_TEXTS_CKPT, "w") as f:
        json.dump(unique_qtexts, f)
    print(f"  Saved query embedding checkpoint.")


# ── Oracle source text embeddings ───────────────────────────────────────────
if os.path.exists(ORACLE_EMBS_CKPT) and os.path.exists(ORACLE_TEXTS_CKPT):
    print("Loading oracle embeddings from checkpoint...")
    with open(ORACLE_TEXTS_CKPT) as f:
        unique_stexts = json.load(f)
    s_all_embs = np.load(ORACLE_EMBS_CKPT)
    stext_emb = {t: e for t, e in zip(unique_stexts, s_all_embs)}
    print(f"  Loaded {len(stext_emb):,} oracle embeddings.")
else:
    unique_stexts = list({r["source_text"] for r in rows_list})
    print(f"Embedding {len(unique_stexts):,} unique oracle source texts...")
    s_all_embs = e5.encode([f"passage: {t}" for t in unique_stexts], batch_size=E5_BATCH,
                            show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True)
    stext_emb = {t: e for t, e in zip(unique_stexts, s_all_embs)}
    np.save(ORACLE_EMBS_CKPT, s_all_embs)
    with open(ORACLE_TEXTS_CKPT, "w") as f:
        json.dump(unique_stexts, f)
    print(f"  Saved oracle embedding checkpoint.")

print("All embeddings ready. Starting R@K evaluation loop...")

# ── R@K evaluation loop ─────────────────────────────────────────────────────
hits = {1: 0, 3: 0, 5: 0, 10: 0}
total = 0
per_llm = {}
per_obf = {}

for idx, row in enumerate(rows_list):
    src_id = row["src_doc_id"]
    q_text = row["query_text"]
    s_text = row["source_text"]
    llm    = row.get("llm", "unknown")
    obf    = row.get("obfuscation", "unknown")

    all_chunks = src_chunks_map.get(src_id, [])
    all_embs   = src_embs_map.get(src_id, None)
    if not all_chunks or all_embs is None or len(all_embs) == 0:
        continue

    oracle_emb = stext_emb.get(s_text)
    if oracle_emb is None:
        continue
    oracle_idx = int(np.argmax(all_embs @ oracle_emb))

    q_emb = qtext_emb.get(q_text)
    if q_emb is None:
        continue
    top10 = np.argsort(all_embs @ q_emb)[::-1][:TOP_K]

    for k in [1, 3, 5, 10]:
        if oracle_idx in top10[:k]:
            hits[k] += 1

    if llm not in per_llm:
        per_llm[llm] = {1: 0, 3: 0, 5: 0, 10: 0, "n": 0}
    per_llm[llm]["n"] += 1
    for k in [1, 3, 5, 10]:
        if oracle_idx in top10[:k]:
            per_llm[llm][k] += 1

    if obf not in per_obf:
        per_obf[obf] = {1: 0, 3: 0, 5: 0, 10: 0, "n": 0}
    per_obf[obf]["n"] += 1
    for k in [1, 3, 5, 10]:
        if oracle_idx in top10[:k]:
            per_obf[obf][k] += 1

    total += 1
    if (idx + 1) % 5000 == 0:
        r5 = hits[5] / total if total else 0
        print(f"  {idx+1}/{len(rows_list)}  R@5={r5:.4f}  total={total}")


def to_rates(d, n_key="n"):
    n = d.get(n_key, 0)
    if n == 0:
        return {}
    return {f"R@{k}": round(d[k] / n, 4) for k in [1, 3, 5, 10]}


result = {
    "dataset": "PAN 2025 validation (stratified subsample)" if N_PAIRS_MAX else "PAN 2025 validation (full)",
    "model": "E5-large-v2",
    "n_pairs": total,
    "n_pairs_full": 223700,
    "subsample_strategy": f"equal-thirds by obfuscation, N_PAIRS_MAX={N_PAIRS_MAX}",
    "chunk_size": CHUNK_SIZE,
    "stride": STRIDE,
    "overall": {f"R@{k}": round(hits[k] / total, 4) for k in [1, 3, 5, 10]},
    "per_llm": {llm: to_rates(d) for llm, d in per_llm.items()},
    "per_obfuscation": {obf: to_rates(d) for obf, d in per_obf.items()},
    "note": (
        "Full-dataset Stage 2 R@K on all positive pairs. Oracle chunk identified "
        "as the source chunk with highest cosine similarity to the oracle source_text. "
        "Supersedes the 50-doc spot-check (pan2025_stage2_results.json)."
    ),
}

print("\n=== PAN 2025 Full Stage 2 R@K ===")
for k in [1, 3, 5, 10]:
    print(f"  R@{k} = {result['overall'][f'R@{k}']}")

with open(OUT_PATH, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved -> {OUT_PATH}")
