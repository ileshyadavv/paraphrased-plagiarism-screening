# Negative construction using containment-based tier assignment
# Replaces the old Jaccard ∈ [0.1, 0.4] threshold with containment ∈ [0.1, 0.4]

import polars as pl
import numpy as np
from pyspark.sql import functions as F, types as T

# ── Setup ──────────────────────────────────────────────────────
def get_latest_ani(spark):
    return spark.read.table("<your-ani-table>")  # the publisher's internal BibDB table

ani = get_latest_ani(spark)

papermill_pairs  = pl.read_parquet("dbfs:/FileStore/thesis/data/raw/papermill/papermill_with_eids.parquet")
papermill_refs   = pl.read_parquet("dbfs:/FileStore/thesis/data/raw/papermill/papermill_reference_lists.parquet")

plag_eids_list = papermill_refs["eid"].unique().to_list()

# ── Candidate sampling: same journals ±2 years ────────────────
journals_df = (
    ani
    .filter(F.col("Eid").isin(plag_eids_list))
    .select(
        F.col("Eid").cast(T.LongType()).alias("plag_eid"),
        F.col("source").getField("sourcetitle").alias("journal"),
        F.col("pub_year").cast(T.IntegerType()).alias("pub_year"),
    )
)

candidates = (
    ani
    .join(
        journals_df.select("journal", "pub_year").distinct(),
        on=[
            ani["source"].getField("sourcetitle") == F.col("journal"),
            (ani["pub_year"].cast(T.IntegerType()) >= (F.col("pub_year") - 2)) &
            (ani["pub_year"].cast(T.IntegerType()) <= (F.col("pub_year") + 2)),
        ],
        how="inner",
    )
    .filter(~F.col("Eid").isin(plag_eids_list))
    .select(F.col("Eid").cast(T.LongType()).alias("eid"),
            F.col("citations").cast(T.ArrayType(T.LongType())).alias("ref_eids"))
    .filter(F.col("ref_eids").isNotNull())
    .distinct()
)

cand_refs_pl   = pl.from_pandas(candidates.toPandas())
plag_eid_to_refs = {
    row["eid"]: set(row["ref_eids"] or [])
    for row in papermill_refs.iter_rows(named=True)
}
cand_eid_to_refs = {
    row["eid"]: set(row["ref_eids"] or [])
    for row in cand_refs_pl.iter_rows(named=True)
}

# ── Measures ───────────────────────────────────────────────────
def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0

def containment(a, b):
    # Use containment for tier assignment — not Jaccard.
    # PaperMill plagiarist papers are large (~158 refs) absorbing smaller sources (~100 refs).
    # Jaccard penalises this asymmetry; containment correctly flags structural similarity.
    denom = min(len(a), len(b))
    return len(a & b) / denom if denom else 0.0

# ── Pair scoring ───────────────────────────────────────────────
records = []
for p_eid, p_refs in plag_eid_to_refs.items():
    for c_eid, c_refs in cand_eid_to_refs.items():
        j = jaccard(p_refs, c_refs)
        c = containment(p_refs, c_refs)
        tier = "hard" if 0.1 <= c <= 0.4 else "medium" if 0 < c < 0.1 else "easy"
        records.append({"plag_eid": p_eid, "neg_eid": c_eid,
                        "jaccard": j, "containment": c, "tier": tier})

neg_pl = pl.DataFrame(records) if records else pl.DataFrame(
    schema={"plag_eid": pl.Int64, "neg_eid": pl.Int64,
            "jaccard": pl.Float64, "containment": pl.Float64, "tier": pl.String}
)

print(f"All candidate pairs: {len(neg_pl)}")
print(neg_pl["tier"].value_counts())
print(f"\nHard negatives (containment 0.1–0.4): {len(neg_pl.filter(pl.col('tier')=='hard'))}")
print(neg_pl.filter(pl.col("tier") == "hard").sort("containment", descending=True).head(20))

# ── Sample and save ────────────────────────────────────────────
sampled_parts = []
for p_eid in plag_eids_list:
    hard   = neg_pl.filter((pl.col("plag_eid") == p_eid) & (pl.col("tier") == "hard"))
    medium = neg_pl.filter((pl.col("plag_eid") == p_eid) & (pl.col("tier") == "medium"))
    easy   = neg_pl.filter((pl.col("plag_eid") == p_eid) & (pl.col("tier") == "easy"))

    n_hard   = min(len(hard), 7)
    n_medium = min(len(medium), max(0, 3 - n_hard))
    n_easy   = min(len(easy),   max(0, 3 - n_hard - n_medium))

    if n_hard   > 0: sampled_parts.append(hard.sample(n=n_hard,   seed=42))
    if n_medium > 0: sampled_parts.append(medium.sample(n=n_medium, seed=42))
    if n_easy   > 0: sampled_parts.append(easy.sample(n=n_easy,   seed=42))

neg_sampled = pl.concat(sampled_parts) if sampled_parts else pl.DataFrame()
print(f"\nSampled {len(neg_sampled)} negatives")
print(neg_sampled["tier"].value_counts())

neg_sampled.write_parquet("dbfs:/FileStore/thesis/data/raw/papermill/papermill_negative_pairs_containment.parquet")
print("Saved → dbfs:/FileStore/thesis/data/raw/papermill/papermill_negative_pairs_containment.parquet")
