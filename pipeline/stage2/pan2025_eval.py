"""
Stage 2 — PAN 2025 alignment evaluation (retrieval proxy).

PAN 2025 provides character-offset ground truth: for each suspicious document,
exact (offset, length) spans indicate which passages were paraphrased and from
which offset in the source document. This enables a Stage 2 retrieval evaluation:

  Given a suspicious passage (query), does E5 retrieve the source chunk
  that CONTAINS the annotated source offset from the full source document?

Important: two types of annotations exist in PAN 2025 truth XMLs
-----------------------------------------------------------------
  plagiarism : reused text derived from the source document (what we want to detect)
  altered    : LLM-generated text added to the suspicious document that is NOT
               from the source. These are NOT plagiarism and must NOT be treated
               as retrieval queries — they have no ground-truth source chunk.

This module evaluates only `plagiarism` features (name="plagiarism").
`altered` features are skipped during extraction. At Stage 3, `altered` passages
serve as hard negatives — a classifier trained on Fake Papers (which has no
independently-generated LLM text) will produce false positives on `altered`
content, making PAN 2025 a genuine out-of-distribution challenge.

Evaluation metrics
------------------
This module reports Recall@k (retrieval proxy): fraction of `plagiarism` passages
for which the correct 500-char source chunk appears in the top-k results.
The official PAN 2025 metric is PlagDet (character-level span precision/recall);
R@k provides an upper bound on what PlagDet recall can achieve.

This is harder than the Fake Papers within-document evaluation:
  1. Cross-document: source is a different arXiv paper (larger, harder corpus)
  2. Three obfuscation levels (simple/medium/hard)
  3. Different LLMs (DeepSeek-R1, Llama-3, Mistral)

Evaluation procedure
--------------------
For each (suspicious doc, source doc) pair:
  1. Parse truth XML → extract plagiarism spans only (skip altered):
     (susp_offset, susp_len, src_offset, src_len, llm, obfuscation)
  2. Extract suspicious passage from susp doc using (susp_offset, susp_len)
  3. Split source doc into overlapping chunks (~500 chars, stride 250)
  4. Find which chunk(s) contain the src_offset → ground truth chunk index
  5. Encode query (suspicious passage) and corpus (source chunks) with E5
  6. Retrieve top-k and check if ground truth chunk is within top-k

Chunking strategy: overlapping sliding window (not paragraph-level) because
PAN 2025 source offsets don't align to paragraph boundaries.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PassagePair:
    """One plagiarised passage pair from a PAN 2025 truth XML."""
    susp_text:     str
    src_text:      str          # ground-truth source span (for reference)
    llm:           str
    obfuscation:   str
    susp_len:      int
    src_len:       int
    src_chunk_idx: int          # index of the source chunk containing src_offset


def _read_span(filepath: str, offset: int, length: int) -> str:
    with open(filepath, encoding="utf-8", errors="replace") as f:
        text = f.read()
    return text[offset: offset + length]


def _chunk_text(text: str, chunk_size: int = 500, stride: int = 250) -> list[str]:
    """Split text into overlapping chunks of ~chunk_size characters."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start: start + chunk_size])
        start += stride
        if start + chunk_size > len(text) and start < len(text):
            chunks.append(text[start:])
            break
    return chunks or [text]


def _find_chunk_for_offset(offset: int, text_len: int,
                            chunk_size: int = 500, stride: int = 250) -> int:
    """Return the chunk index that best contains `offset`."""
    best_idx = 0
    best_overlap = -1
    start = 0
    idx = 0
    while start < text_len:
        end = min(start + chunk_size, text_len)
        # How many chars of [offset, offset+1) are in [start, end)?
        overlap = 1 if start <= offset < end else 0
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx
        start += stride
        idx += 1
        if start >= text_len:
            break
    return best_idx


def extract_pairs_from_xml(
    xml_path: str,
    susp_dir: str,
    src_dir: str,
    chunk_size: int = 500,
    stride: int = 250,
) -> list[PassagePair]:
    """
    Parse one PAN 2025 truth XML and return passage pairs with chunk indices.

    Parameters
    ----------
    xml_path  : path to truth XML (e.g. suspicious-document020468-...xml)
    susp_dir  : directory containing suspicious .txt files
    src_dir   : directory containing source .txt files
    chunk_size: characters per source chunk (default 500 ≈ 1 paragraph)
    stride    : sliding window stride for overlapping chunks

    Returns
    -------
    List of PassagePair — one per plagiarism annotation in the XML
    """
    root = ET.parse(xml_path).getroot()
    susp_filename = root.get("reference")
    susp_path = os.path.join(susp_dir, susp_filename)

    pairs: list[PassagePair] = []
    for feat in root:
        if feat.get("name") != "plagiarism":
            continue
        src_ref  = feat.get("source_reference")
        src_path = os.path.join(src_dir, src_ref)
        if not os.path.exists(susp_path) or not os.path.exists(src_path):
            continue

        t_off  = int(feat.get("this_offset",   0))
        t_len  = int(feat.get("this_length",   0))
        s_off  = int(feat.get("source_offset", 0))
        s_len  = int(feat.get("source_length", 0))
        llm    = feat.get("llm",         "unknown")
        obf    = feat.get("obfuscation", "unknown")

        if t_len == 0 or s_len == 0:
            continue

        susp_text = _read_span(susp_path, t_off, t_len)
        src_text  = _read_span(src_path,  s_off, s_len)

        # Determine which chunk of the source document contains s_off
        with open(src_path, encoding="utf-8", errors="replace") as f:
            src_full_len = len(f.read())
        chunk_idx = _find_chunk_for_offset(s_off, src_full_len, chunk_size, stride)

        pairs.append(PassagePair(
            susp_text=susp_text,
            src_text=src_text,
            llm=llm,
            obfuscation=obf,
            susp_len=t_len,
            src_len=s_len,
            src_chunk_idx=chunk_idx,
        ))
    return pairs


def evaluate_pan2025_stage2(
    spot_check_dir: str,
    spot_truth_dir: str,
    k_vals: list[int] | None = None,
    chunk_size: int = 500,
    stride: int = 250,
    device: str = "cpu",
    batch_size: int = 32,
) -> dict:
    """
    Run Stage 2 (E5) alignment evaluation on PAN 2025 spot check (50 documents).

    Returns a dict with:
      overall:      {k: recall@k}
      per_llm:      {llm: {k: recall@k}}
      per_obf:      {obfuscation: {k: recall@k}}
      n_pairs:      total evaluated pairs
      n_docs:       number of documents evaluated
    """
    import glob
    from sentence_transformers import SentenceTransformer
    from pipeline.stage2.align import top_k_cosine

    if k_vals is None:
        k_vals = [1, 3, 5, 10]

    susp_dir  = os.path.join(spot_check_dir, "susp")
    src_dir   = os.path.join(spot_check_dir, "src")
    xml_files = sorted(glob.glob(os.path.join(spot_truth_dir, "*.xml")))

    model = SentenceTransformer("intfloat/e5-large-v2", device=device)

    all_pairs: list[PassagePair] = []
    for xml_path in xml_files:
        all_pairs.extend(
            extract_pairs_from_xml(xml_path, susp_dir, src_dir, chunk_size, stride)
        )

    if not all_pairs:
        return {"error": "No pairs extracted — check paths"}

    # Collect all unique source documents needed
    src_docs: dict[str, list[str]] = {}  # src_filename → chunks
    for xml_path in xml_files:
        root = ET.parse(xml_path).getroot()
        for feat in root:
            if feat.get("name") != "plagiarism":
                continue
            src_ref  = feat.get("source_reference")
            src_path = os.path.join(src_dir, src_ref)
            if src_ref not in src_docs and os.path.exists(src_path):
                with open(src_path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                src_docs[src_ref] = _chunk_text(text, chunk_size, stride)

    print(f"Extracted {len(all_pairs)} passage pairs from {len(xml_files)} documents")
    print(f"Source corpus: {len(src_docs)} documents, "
          f"avg {np.mean([len(c) for c in src_docs.values()]):.0f} chunks/doc")

    # Per-document evaluation (to avoid mixing corpora across documents)
    hits       = {k: 0 for k in k_vals}
    llm_hits:  dict[str, dict[int, int]] = {}
    obf_hits:  dict[str, dict[int, int]] = {}
    llm_n:     dict[str, int] = {}
    obf_n:     dict[str, int] = {}
    n_evaluated = 0

    # Group passage pairs by source document for per-corpus evaluation.
    # Store the susp_ref alongside each feature at parse time so we do not
    # need a second parse + object-identity lookup later.
    from collections import defaultdict

    PairRecord = tuple  # (susp_ref, t_off, t_len, s_off, llm, obf)
    pairs_by_src: dict[str, list[PairRecord]] = defaultdict(list)
    for xml_path in xml_files:
        root = ET.parse(xml_path).getroot()
        susp_ref = root.get("reference", "")
        for feat in root:
            if feat.get("name") != "plagiarism":
                continue
            src_ref = feat.get("source_reference", "")
            if src_ref not in src_docs:
                continue
            pairs_by_src[src_ref].append((
                susp_ref,
                int(feat.get("this_offset",   0)),
                int(feat.get("this_length",   0)),
                int(feat.get("source_offset", 0)),
                feat.get("llm",         "unknown"),
                feat.get("obfuscation", "unknown"),
            ))

    for src_ref, records in pairs_by_src.items():
        chunks = src_docs[src_ref]
        susp_texts = []
        gt_indices = []
        llms_local = []
        obfs_local = []

        with open(os.path.join(src_dir, src_ref), encoding="utf-8", errors="replace") as f:
            src_full_len = len(f.read())

        for susp_ref, t_off, t_len, s_off, llm, obf in records:
            if t_len == 0:
                continue
            susp_path = os.path.join(susp_dir, susp_ref)
            if not os.path.exists(susp_path):
                continue

            susp_text = _read_span(susp_path, t_off, t_len)
            chunk_idx = _find_chunk_for_offset(s_off, src_full_len, chunk_size, stride)

            susp_texts.append(f"query: {susp_text}")
            gt_indices.append(chunk_idx)
            llms_local.append(llm)
            obfs_local.append(obf)

        if not susp_texts:
            continue

        # Encode queries and corpus
        q_embs = model.encode(susp_texts, normalize_embeddings=True,
                              batch_size=batch_size, show_progress_bar=False
                              ).astype(np.float32)
        c_embs = model.encode(
            [f"passage: {c}" for c in chunks],
            normalize_embeddings=True, batch_size=batch_size,
            show_progress_bar=False,
        ).astype(np.float32)

        for q_idx, (q_emb, gt_idx, llm, obf) in enumerate(
            zip(q_embs, gt_indices, llms_local, obfs_local)
        ):
            top_idx, _ = top_k_cosine(q_emb, c_embs, max(k_vals))
            n_evaluated += 1

            # Initialise per-LLM / per-obf dicts
            llm_hits.setdefault(llm, {k: 0 for k in k_vals})
            llm_n.setdefault(llm, 0)
            obf_hits.setdefault(obf, {k: 0 for k in k_vals})
            obf_n.setdefault(obf, 0)
            llm_n[llm] += 1
            obf_n[obf] += 1

            for k in k_vals:
                if gt_idx in top_idx[:k]:
                    hits[k] += 1
                    llm_hits[llm][k] += 1
                    obf_hits[obf][k] += 1

    overall = {k: hits[k] / n_evaluated if n_evaluated else 0.0 for k in k_vals}
    per_llm = {
        llm: {k: llm_hits[llm][k] / llm_n[llm] for k in k_vals}
        for llm in llm_hits
    }
    per_obf = {
        obf: {k: obf_hits[obf][k] / obf_n[obf] for k in k_vals}
        for obf in obf_hits
    }

    return {
        "overall":   overall,
        "per_llm":   per_llm,
        "per_obf":   per_obf,
        "n_pairs":   n_evaluated,
        "n_docs":    len(xml_files),
        "chunk_size": chunk_size,
        "stride":     stride,
    }
