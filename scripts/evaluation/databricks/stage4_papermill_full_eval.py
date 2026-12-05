"""
Stage 4 — PaperMill GPU inference (Databricks).

E5 alignment + ModernBERT scoring for all PaperMill pairs.
Produces the excerpt scores parquet; aggregation and metrics are computed
locally via scripts/evaluation/local/stage4_papermill_full_eval.py (system-level)
and scripts/evaluation/local/stage4_papermill_text_only_eval.py (text-only).

Inputs (all must exist on DBFS before submitting):
  /dbfs/FileStore/thesis/data/papermill/papermill_all_fulltexts.parquet
      Schema: eid (i64), pii (str), sections (list[str])
      Run scripts/data/fetch_papermill_fulltexts.py first if missing.
  /dbfs/FileStore/thesis/data/stage4/stage1_scores.parquet
      Copy of data/results/papermill/stage1_eval_all_pairs.parquet.

Output:
  /dbfs/FileStore/thesis/models/stage4/papermill_stage4_excerpt_scores.parquet
      Per-excerpt (plag_eid, src_eid, label, s1_score, mb_score) rows.

After the run:
  databricks fs cp \\
      dbfs:/FileStore/thesis/models/stage4/papermill_stage4_excerpt_scores.parquet \\
      data/results/papermill/papermill_stage4_excerpt_scores.parquet
  python scripts/evaluation/local/stage4_papermill_full_eval.py
  python scripts/evaluation/local/stage4_papermill_text_only_eval.py
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
    "transformers>=4.49,<5.0", "sentence-transformers>=2.7",
    "polars>=1.0", "-q"])

import os
import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer

# ── Paths ─────────────────────────────────────────────────────────────────────
FULLTEXTS_PATH = "/dbfs/FileStore/thesis/data/papermill/papermill_all_fulltexts.parquet"
S1_PATH        = "/dbfs/FileStore/thesis/data/stage4/stage1_scores.parquet"
MB_CKPT        = "/dbfs/FileStore/thesis/models/stage3/modernbert-best"
OUT_DIR        = "/dbfs/FileStore/thesis/models/stage4"
OUT_PARQUET    = f"{OUT_DIR}/papermill_stage4_excerpt_scores.parquet"

# ── Hyperparameters ───────────────────────────────────────────────────────────
TOP_K      = 5
CHUNK_SIZE = 500
STRIDE     = 250
MIN_PARA   = 100
E5_BATCH   = 64
MB_BATCH   = 16
MAX_LENGTH = 512
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}  |  TOP_K={TOP_K}  |  CHUNK_SIZE={CHUNK_SIZE}")


def chunk_text(text: str) -> list[str]:
    chunks = []
    for i in range(0, max(1, len(text) - CHUNK_SIZE + 1), STRIDE):
        c = text[i:i + CHUNK_SIZE].strip()
        if len(c) >= MIN_PARA:
            chunks.append(c)
    if not chunks and len(text) >= MIN_PARA:
        chunks.append(text[:CHUNK_SIZE].strip())
    return chunks


# ── Load data ─────────────────────────────────────────────────────────────────
print("\nLoading Stage 1 eval pairs...")
s1_df = pl.read_parquet(S1_PATH)
n_pos = int((s1_df["label"] == 1).sum())
n_neg = int((s1_df["label"] == 0).sum())
print(f"  {len(s1_df)} pairs  pos={n_pos}  neg={n_neg}")

print("\nLoading full texts...")
ft_df = pl.read_parquet(FULLTEXTS_PATH)
eid_to_text: dict[int, str] = {}
for row in ft_df.iter_rows(named=True):
    eid  = int(row["eid"])
    secs = row["sections"]
    eid_to_text[eid] = " ".join(secs) if isinstance(secs, list) else str(secs)
print(f"  {len(eid_to_text)} papers loaded")
del ft_df

# ── Load E5 ───────────────────────────────────────────────────────────────────
print("\nLoading E5-large-v2...")
e5 = SentenceTransformer("intfloat/e5-large-v2", device=DEVICE)

def embed(texts: list[str], prefix: str = "passage") -> np.ndarray:
    prefixed = [f"{prefix}: {t}" for t in texts]
    return e5.encode(prefixed, batch_size=E5_BATCH, show_progress_bar=False,
                     normalize_embeddings=True, convert_to_numpy=True)


# ── Stage 2: E5 alignment ─────────────────────────────────────────────────────
print(f"\n=== Stage 2: E5 alignment on {len(s1_df)} pairs ===")
excerpt_rows: list[dict] = []
skipped = 0

for i, row in enumerate(s1_df.iter_rows(named=True)):
    plag_eid = int(row["plag_eid"])
    src_eid  = int(row["src_eid"])
    label    = int(row["label"])
    s1_score = float(row["containment"])

    plag_text = eid_to_text.get(plag_eid, "")
    src_text  = eid_to_text.get(src_eid,  "")

    if not plag_text or not src_text:
        skipped += 1
        if i % 20 == 0:
            print(f"  {i}/{len(s1_df)}  [skip — missing text]  pair=({plag_eid},{src_eid})")
        continue

    plag_chunks = chunk_text(plag_text)
    src_chunks  = chunk_text(src_text)
    if not plag_chunks or not src_chunks:
        skipped += 1
        continue

    emb_q = embed(plag_chunks, prefix="query")
    emb_s = embed(src_chunks,  prefix="passage")

    # Sliding-window merged embeddings (paragraph-merge evasion)
    if len(src_chunks) > 1:
        sw = np.array([(emb_s[j] + emb_s[j+1]) / 2
                        for j in range(len(emb_s) - 1)])
        sw /= np.maximum(np.linalg.norm(sw, axis=1, keepdims=True), 1e-9)
        emb_s_ext      = np.vstack([emb_s, sw])
        src_chunks_ext = src_chunks + [src_chunks[j] + " " + src_chunks[j+1]
                                        for j in range(len(src_chunks) - 1)]
    else:
        emb_s_ext      = emb_s
        src_chunks_ext = src_chunks

    sims = emb_q @ emb_s_ext.T
    for qi in range(len(plag_chunks)):
        for si in np.argsort(sims[qi])[::-1][:TOP_K]:
            excerpt_rows.append({
                "pair_idx":    i,
                "plag_eid":    plag_eid,
                "src_eid":     src_eid,
                "label":       label,
                "s1_score":    s1_score,
                "query_text":  plag_chunks[qi],
                "source_text": src_chunks_ext[int(si)],
                "e5_sim":      round(float(sims[qi, si]), 4),
            })

    if i % 10 == 0:
        print(f"  {i}/{len(s1_df)}  pairs_with_text={(i+1-skipped)}  excerpts={len(excerpt_rows)}")

print(f"\nStage 2 done: {len(excerpt_rows):,} excerpts  |  {skipped} pairs skipped (no text)")
del e5
torch.cuda.empty_cache()

aligned_df = pl.DataFrame(excerpt_rows)
aligned_df.write_parquet(OUT_PARQUET)
print(f"Aligned excerpts saved → {OUT_PARQUET}")


# ── Stage 3: ModernBERT scoring ───────────────────────────────────────────────
print("\n=== Stage 3: ModernBERT scoring ===")
tokenizer = AutoTokenizer.from_pretrained(MB_CKPT)
mb_model  = (
    AutoModelForSequenceClassification
    .from_pretrained(MB_CKPT, attn_implementation="eager")
    .eval().to(DEVICE)
)
print(f"  Loaded ModernBERT  |  {len(aligned_df):,} excerpts  |  MB_BATCH={MB_BATCH}")

texts_q   = aligned_df["query_text"].to_list()
texts_s   = aligned_df["source_text"].to_list()
all_probs = []
for i in range(0, len(texts_q), MB_BATCH):
    enc = tokenizer(
        texts_q[i:i+MB_BATCH], texts_s[i:i+MB_BATCH],
        truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt",
    ).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(mb_model(**enc).logits.float(), dim=-1)[:, 1]
    all_probs.extend(probs.cpu().numpy().tolist())
    if i % 500 == 0:
        print(f"  {i}/{len(texts_q)}")

scored_df = aligned_df.with_columns(
    pl.Series("mb_score", all_probs, dtype=pl.Float32)
)
scored_df.write_parquet(OUT_PARQUET)
print(f"Excerpt scores (with MB) saved → {OUT_PARQUET}")
del mb_model, tokenizer
torch.cuda.empty_cache()

print("\nInference complete.")
print(f"Download: databricks fs cp {OUT_PARQUET} \\")
print( "    data/results/papermill/papermill_stage4_excerpt_scores.parquet")
print("Then run locally:")
print("  python scripts/evaluation/local/stage4_papermill_full_eval.py")
print("  python scripts/evaluation/local/stage4_papermill_text_only_eval.py")
