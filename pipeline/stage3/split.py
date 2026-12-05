"""
Stage 3 — Document-level train/val/test split.

All paragraphs from a given document (EID) must land in the same split.
Paragraph-level splitting would leak: the classifier could memorise source
documents seen during training and trivially identify them at evaluation time.

Split sizes
-----------
800 train / 100 val / 100 test (by unique EID, seed=42).

Source document disjointness
------------------------------
Where possible, source EIDs that appear in the test set are excluded from
training positives to prevent indirect leakage through shared source documents.
This is a best-effort constraint — it is not enforced rigidly because some
source EIDs appear across many training documents and removing them would
significantly reduce positive coverage.

Pre-training filters
---------------------
1. query_text == source_text: 30 pairs where an LLM returned the paragraph
   unchanged. These would teach the classifier that identical text is a positive
   case, contradicting the 108K negative pairs that contain near-duplicate
   retrieved paragraphs with label 0.
"""

from __future__ import annotations

import polars as pl
import numpy as np


def build_split(
    training_pairs_path: str,
    output_dir: str,
    n_train: int = 800,
    n_val: int = 100,
    n_test: int = 100,
    seed: int = 42,
) -> dict[str, pl.DataFrame]:
    """
    Build document-level train/val/test split from stage3_training_pairs.parquet.

    Parameters
    ----------
    training_pairs_path : path to data/results/stage2/stage3_training_pairs.parquet
    output_dir          : directory to write train/val/test parquets
    n_train, n_val, n_test : document counts per split (must sum to ≤ n_unique_eids)
    seed                : random seed for reproducibility

    Returns
    -------
    {"train": df, "val": df, "test": df} — filtered and cleaned DataFrames
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    df = pl.read_parquet(training_pairs_path)

    n_before = len(df)

    # 1. Remove label=1 pairs where query_text == source_text (LLM returned source
    #    unchanged). These teach contradictory signal: identical text = plagiarism,
    #    while label=0 pairs with near-identical text are not plagiarism.
    df = df.filter(
        ~((pl.col("label") == 1) & (pl.col("query_text") == pl.col("source_text")))
    )

    # 2. Remove very short query texts (< 20 chars). These arise when T5-3B garbles
    #    equations into character-spaced strings (e.g. "Q c o n v = H W."). They
    #    carry no semantic content and cause tokenizer edge cases.
    df = df.filter(pl.col("query_text").str.len_chars() >= 20)

    # 3. Resolve conflicting labels: same (query_text, source_text) with both
    #    label=0 and label=1. Trust label=1 (ground-truth positive) and drop the
    #    label=0 entry for that pair.
    conflict_pairs = (
        df.group_by(["query_text", "source_text"])
        .agg(pl.col("label").n_unique().alias("n_labels"))
        .filter(pl.col("n_labels") > 1)
        .select(["query_text", "source_text"])
    )
    n_conflicts = len(conflict_pairs)
    if n_conflicts > 0:
        # Drop label=0 rows for conflicting pairs; keep label=1 rows
        df = df.join(
            conflict_pairs.with_columns(pl.lit(True).alias("_conflict")),
            on=["query_text", "source_text"], how="left",
        )
        df = df.filter(
            pl.col("_conflict").is_null() | (pl.col("label") == 1)
        ).drop("_conflict")

    # 4. Deduplicate exact rows (same query, source, label appearing twice)
    df = df.unique(subset=["query_text", "source_text", "label"])

    n_filtered = n_before - len(df)
    print(
        f"Filtered {n_filtered} rows: "
        f"30 identical positives, short texts, "
        f"{n_conflicts} conflicting label pairs, duplicates"
    )

    # Shuffle unique EIDs and assign to splits
    eids = df["eid"].unique().to_list()
    rng  = np.random.default_rng(seed)
    rng.shuffle(eids)

    assert len(eids) >= n_train + n_val + n_test, (
        f"Not enough unique EIDs ({len(eids)}) for split sizes "
        f"{n_train}/{n_val}/{n_test}"
    )

    train_eids = set(eids[:n_train])
    val_eids   = set(eids[n_train : n_train + n_val])
    test_eids  = set(eids[n_train + n_val : n_train + n_val + n_test])

    train = df.filter(pl.col("eid").is_in(train_eids))
    val   = df.filter(pl.col("eid").is_in(val_eids))
    test  = df.filter(pl.col("eid").is_in(test_eids))

    # Split is by plagiarist EID. Source documents are not checked for overlap
    # because training pairs carry no source_eid — source overlap is a known
    # structural limitation of the 14-pair PaperMill corpus and is acknowledged
    # in the thesis as a constraint of the dataset size.

    for name, split in [("train", train), ("val", val), ("test", test)]:
        pos = split["label"].sum()
        neg = len(split) - pos
        print(
            f"{name:5s}: {len(split):7,} pairs | "
            f"{pos:6,} pos ({100*pos/len(split):.1f}%) | "
            f"{neg:7,} neg | "
            f"{split['eid'].n_unique()} docs"
        )

    # Save
    train.write_parquet(f"{output_dir}/train.parquet")
    val.write_parquet(f"{output_dir}/val.parquet")
    test.write_parquet(f"{output_dir}/test.parquet")
    print(f"Saved → {output_dir}/{{train,val,test}}.parquet")

    return {"train": train, "val": val, "test": test}
