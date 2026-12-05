"""
PAN 2025 Excerpt Pair Builder for Stage 3 + Stage 4 Evaluation.

Handles both train and validation splits — pass --split train or --split val.

Positive pairs:  from document pairs WITH plagiarism annotations
                 → each <feature name="plagiarism"> tag gives one (susp_span, src_span, label=1)

Negative pairs:  from document pairs WITH ZERO plagiarism annotations (~30.6% of val set)
                 → these are genuine PAN negatives: the susp doc was paired with the src doc
                   but has NO plagiarised content. Passage chunks from these pairs are
                   authentic hard negatives (within-pairing, same-domain, not plagiarised).
                   This is far better than cross-document negatives.

Val dataset:  7,976 doc pairs → 5,538 positive doc pairs + 2,438 negative doc pairs
              223,700 positive excerpt pairs + ~223,700 sampled negative excerpt pairs (1:1)

Document-level ground truth (for Stage 4):
  susp_doc_id + src_doc_id columns preserved in output → group by these to get
  document-level risk scores. Document label = 1 if any excerpt is positive, else 0.

Run from project root:
  # Validation set (already downloaded):
  .venv/bin/python3 scripts/data/pan2025_build_pairs.py --split val

  # Training set (download pan25-generated-plagiarism-detection-train.zip from
  # zenodo.org/records/14969012 and unzip to data/raw/pan2025/ first):
  .venv/bin/python3 scripts/data/pan2025_build_pairs.py --split train

  # Custom paths:
  .venv/bin/python3 scripts/data/pan2025_build_pairs.py \\
      --data-dir data/raw/pan2025/01_train/01_train \\
      --truth-dir data/raw/pan2025/01_train/01_train_truth \\
      --out data/results/stage3/pan2025_train_pairs.parquet
"""

import argparse, os, random
from pathlib import Path
from xml.etree import ElementTree as ET
import polars as pl

# ── Argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["train", "val"], default="val",
                    help="Which PAN 2025 split to process (default: val)")
parser.add_argument("--data-dir",  type=Path, default=None,
                    help="Override path to split directory (contains susp/, src/, pairs)")
parser.add_argument("--truth-dir", type=Path, default=None,
                    help="Override path to truth directory (contains XML annotations)")
parser.add_argument("--out", type=Path, default=None,
                    help="Override output parquet path")
args = parser.parse_args()

# ── Default paths per split ───────────────────────────────────────────────────
SPLIT_DEFAULTS = {
    "val": {
        "data_dir":  Path("data/raw/pan2025/02_validation/02_validation"),
        "truth_dir": Path("data/raw/pan2025/02_validation/02_validation_truth"),
        "out":       Path("data/results/stage3/pan2025_val_pairs.parquet"),
    },
    "train": {
        "data_dir":  Path("data/raw/pan2025/01_train/01_train"),
        "truth_dir": Path("data/raw/pan2025/01_train/01_train_truth"),
        "out":       Path("data/results/stage3/pan2025_train_pairs.parquet"),
    },
}

defaults  = SPLIT_DEFAULTS[args.split]
DATA_DIR  = args.data_dir  or defaults["data_dir"]
TRUTH_DIR = args.truth_dir or defaults["truth_dir"]
OUT_PATH  = args.out       or defaults["out"]

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"{DATA_DIR} not found.\n"
        f"Download the PAN 2025 {args.split} zip from zenodo.org/records/14969012 "
        f"and unzip to data/raw/pan2025/. "
        f"Use --data-dir / --truth-dir if the unzipped structure differs."
    )

print(f"Split:     {args.split}")
print(f"Data dir:  {DATA_DIR}")
print(f"Truth dir: {TRUTH_DIR}")
print(f"Output:    {OUT_PATH}")

SEED       = 42
MIN_CHARS  = 100
MAX_CHARS  = 2000
CHUNK_SIZE = 800   # ~mean passage length per PAN 2025 README

rng = random.Random(SEED)

pairs_file = DATA_DIR / "pairs"
doc_pairs  = []
with open(pairs_file) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 2:
            doc_pairs.append((parts[0], parts[1]))

print(f"Total document pairs: {len(doc_pairs)}")

# ── Classify doc pairs into positive / negative ───────────────────────────────
pos_doc_pairs = []   # have at least one plagiarism annotation
neg_doc_pairs = []   # zero plagiarism annotations (genuine PAN negatives)

for susp_name, src_name in doc_pairs:
    susp_id = susp_name.replace(".txt", "")
    src_id  = src_name.replace(".txt", "")
    xml_candidates = [
        TRUTH_DIR / f"{susp_id}-{src_id}.xml",
        TRUTH_DIR / f"{susp_id}-{susp_id.replace('suspicious-document','source-document')}.xml",
    ]
    xml_path = next((p for p in xml_candidates if p.exists()), None)
    if xml_path is None:
        for fname in TRUTH_DIR.iterdir():
            if fname.name.startswith(susp_id):
                xml_path = fname
                break
    if xml_path is None:
        continue

    root  = ET.parse(xml_path).getroot()
    n_plag = sum(1 for f in root.findall("feature") if f.get("name") == "plagiarism")

    if n_plag > 0:
        pos_doc_pairs.append((susp_name, src_name, xml_path))
    else:
        neg_doc_pairs.append((susp_name, src_name))

print(f"  Positive doc pairs (have plagiarism): {len(pos_doc_pairs)}")
print(f"  Negative doc pairs (zero plagiarism): {len(neg_doc_pairs)}")

# ── Extract positive excerpt pairs ────────────────────────────────────────────
positives = []

for susp_name, src_name, xml_path in pos_doc_pairs:
    susp_text = (DATA_DIR / "susp" / susp_name).read_text(encoding="utf-8", errors="replace")
    src_text  = (DATA_DIR / "src"  / src_name).read_text(encoding="utf-8", errors="replace")

    root = ET.parse(xml_path).getroot()
    for feat in root.findall("feature"):
        if feat.get("name") != "plagiarism":
            continue
        try:
            t_off = int(feat.get("this_offset"))
            t_len = int(feat.get("this_length"))
            s_off = int(feat.get("source_offset"))
            s_len = int(feat.get("source_length"))
        except (TypeError, ValueError):
            continue

        susp_span = susp_text[t_off : t_off + t_len].strip()
        src_span  = src_text[s_off  : s_off  + s_len].strip()

        if len(susp_span) < MIN_CHARS or len(src_span) < MIN_CHARS:
            continue

        positives.append({
            "query_text":   susp_span[:MAX_CHARS],
            "source_text":  src_span[:MAX_CHARS],
            "label":        1,
            "llm":          feat.get("llm", "unknown"),
            "obfuscation":  feat.get("obfuscation", "unknown"),
            "susp_doc_id":  susp_name.replace(".txt", ""),
            "src_doc_id":   src_name.replace(".txt", ""),
        })

print(f"Positive excerpt pairs: {len(positives)}")

# ── Build negative excerpt pairs from genuine PAN negative doc pairs ───────────
# Split documents into CHUNK_SIZE chunks and randomly pair susp chunk with src chunk.
# These are within-pairing negatives: same (susp_doc, src_doc) context as the task
# expects, but the content is genuinely not plagiarised.

def chunk_text(text, size=CHUNK_SIZE):
    """Split text into non-overlapping chunks of ~size chars, sentence-boundary aware."""
    chunks = []
    start  = 0
    while start < len(text):
        end = min(start + size, len(text))
        # Try to break at sentence boundary
        if end < len(text):
            for sep in [". ", ".\n", "! ", "? "]:
                pos = text.rfind(sep, start, end)
                if pos > start + size // 2:
                    end = pos + 1
                    break
        chunk = text[start:end].strip()
        if len(chunk) >= MIN_CHARS:
            chunks.append(chunk)
        start = end
    return chunks

n_needed_per_neg = max(1, len(positives) // max(len(neg_doc_pairs), 1) + 1)
print(f"Sampling ~{n_needed_per_neg} negative pairs per negative doc pair")

negatives  = []
for susp_name, src_name in neg_doc_pairs:
    susp_text = (DATA_DIR / "susp" / susp_name).read_text(encoding="utf-8", errors="replace")
    src_text  = (DATA_DIR / "src"  / src_name).read_text(encoding="utf-8", errors="replace")

    susp_chunks = chunk_text(susp_text)
    src_chunks  = chunk_text(src_text)

    if not susp_chunks or not src_chunks:
        continue

    n_sample = min(n_needed_per_neg, len(susp_chunks) * len(src_chunks))
    sampled_susp = rng.choices(susp_chunks, k=n_sample)
    sampled_src  = rng.choices(src_chunks,  k=n_sample)

    for sq, ss in zip(sampled_susp, sampled_src):
        negatives.append({
            "query_text":   sq[:MAX_CHARS],
            "source_text":  ss[:MAX_CHARS],
            "label":        0,
            "llm":          "none",
            "obfuscation":  "none",
            "susp_doc_id":  susp_name.replace(".txt", ""),
            "src_doc_id":   src_name.replace(".txt", ""),
        })

# Trim negatives to match positive count (1:1 ratio)
rng.shuffle(negatives)
negatives = negatives[:len(positives)]
print(f"Negative excerpt pairs: {len(negatives)}")

# ── Combine and save ──────────────────────────────────────────────────────────
all_pairs = positives + negatives
rng.shuffle(all_pairs)
df = pl.DataFrame(all_pairs)

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.write_parquet(str(OUT_PATH))

print(f"\nFinal dataset:")
print(f"  Total pairs: {len(df):,}")
print(f"  Positives:   {df['label'].sum():,}")
print(f"  Negatives:   {len(df) - df['label'].sum():,}")
print(f"\nObfuscation distribution (positives):")
print(df.filter(pl.col("label") == 1).group_by("obfuscation").len().sort("obfuscation"))
print(f"\nLLM distribution (positives):")
print(df.filter(pl.col("label") == 1).group_by("llm").len().sort("llm"))
print(f"\nSaved -> {OUT_PATH}")
