"""
Fetch full texts for ALL PaperMill papers — positive and negative pairs.

Reads every (plag_eid, src_eid) pair from the complete Stage 1 evaluation set,
resolves EIDs to PIIs via BibDB, and pulls sectioned body text from the
FullTextStore S3 mount.  Saves one authoritative parquet to DBFS.

Run order: after stage1_eval_all_pairs.parquet exists on DBFS.
Run before: stage4_papermill_negatives.py (which reads from the output of this script).

Outputs:
  /dbfs/FileStore/thesis/data/papermill/papermill_all_fulltexts.parquet
    Schema: eid (i64), pii (str), sections (list[str])
    One row per paper; sections = paragraphs with len >= MIN_PARA_LEN

  /dbfs/FileStore/thesis/data/papermill/papermill_fulltexts_coverage.json
    Coverage summary: n_found / n_total, list of missing (eid, pii) pairs
"""
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install",
                       "polars>=1.0", "-q"])

import json, os
import polars as pl
from pyspark.sql import SparkSession
from pyspark.sql.functions import col as F

S3_MOUNT     = "<your-databricks-mount>/papermill_papers_full_texts_posneg"
FT_TABLE    = "<your-databricks-table>"  # internal full-text table (redacted)
FT_XML      = "<your-databricks-xml-table>"  # internal XML table (redacted)
S1_PATH      = "/dbfs/FileStore/thesis/data/stage4/stage1_scores.parquet"
OUT_DIR     = "/dbfs/FileStore/thesis/data/papermill"
OUT_PARQUET = f"{OUT_DIR}/papermill_all_fulltexts.parquet"
OUT_COV     = f"{OUT_DIR}/papermill_fulltexts_coverage.json"
MIN_PARA_LEN = 100

os.makedirs(OUT_DIR, exist_ok=True)
spark = SparkSession.builder.getOrCreate()
print("Session ready.")

# ── 1. Collect all unique EIDs from the PaperMill eval set ──────────────────────
print("\nLoading Stage 1 eval pairs...")
s1 = pl.read_parquet(S1_PATH)
all_eids = list(
    set(s1["plag_eid"].to_list()) | set(s1["src_eid"].to_list())
)
n_pos_pairs = int((s1["label"] == 1).sum())
n_neg_pairs = int((s1["label"] == 0).sum())
print(f"  {len(s1)} pairs ({n_pos_pairs} pos + {n_neg_pairs} neg)")
print(f"  Unique EIDs: {len(all_eids)}")

# ── 2. Resolve EIDs → PIIs via BibDB ────────────────────────────────────────────
print("\nQuerying BibDB for EID→PII mapping...")
spark.sql("USE <metastore>")
ani_names  = sorted(r.tableName for _, r in spark.sql("SHOW TABLES").toPandas().iterrows()
                    if "ani_2" in r.tableName and "open" not in r.tableName)
ani_table  = ani_names[-1]
print(f"  Using <metastore>.{ani_table}")

ani_pii_df = (
    spark.table(f"<metastore>.{ani_table}")
    .filter(F("Eid").isin(all_eids))
    .select(F("Eid").cast("long").alias("eid"), F("PII").alias("pii"))
    .filter(F("pii").isNotNull())
    .toPandas()
)
eid_to_pii = {int(r["eid"]): str(r["pii"]) for _, r in ani_pii_df.iterrows()}
pii_to_eid = {v: k for k, v in eid_to_pii.items()}
all_piis   = list(pii_to_eid.keys())
print(f"  Resolved {len(eid_to_pii)} / {len(all_eids)} EIDs to PIIs")

# ── 3. Fetch full texts from S3 mount ────────────────────────────────────────
print(f"\nReading from S3 mount ({S3_MOUNT})...")
ft_raw   = spark.read.parquet(S3_MOUNT)
total_s3 = ft_raw.count()
print(f"  S3 bucket total rows: {total_s3}")

ft_df = (
    ft_raw
    .filter(F("key").isin(all_piis))
    .select("key", "comp_text")
    .toPandas()
)
print(f"  Matched: {len(ft_df)} / {len(all_piis)} PIIs")

# ── 4. Extract paragraph text from comp_text structs ─────────────────────────
rows = []
for _, row in ft_df.iterrows():
    pii      = str(row["key"])
    eid      = pii_to_eid.get(pii)
    raw      = row["comp_text"] if row["comp_text"] is not None else []
    sections = []
    for s in raw:
        try:
            text = s["cleaned_text"] if s is not None else ""
            if text and len(text) >= MIN_PARA_LEN:
                sections.append(text)
        except (KeyError, TypeError, AttributeError):
            continue
    if sections:
        rows.append({"eid": eid, "pii": pii, "sections": sections})

print(f"  Papers with usable text from S3: {len(rows)} / {len(ft_df)}")

# ── 4b. Supplement from internal comp_text table (OA papers, ~7 additional) ─────
found_piis = {r["pii"] for r in rows}
remaining  = [p for p in all_piis if p not in found_piis]
if remaining:
    print(f"\nSearching internal comp_text table for {len(remaining)} remaining PIIs...")
    try:
        ft_internal = (
            spark.table(FT_TABLE)
            .filter(F("PII").isin(remaining))
            .select(F("PII").alias("key"), "comp_text")
            .toPandas()
        )
        for _, row in ft_internal.iterrows():
            pii = str(row["key"])
            eid = pii_to_eid.get(pii)
            raw = row["comp_text"] if row["comp_text"] is not None else []
            sections = []
            for s in raw:
                try:
                    text = s["cleaned_text"] if s is not None else ""
                    if text and len(text) >= MIN_PARA_LEN:
                        sections.append(text)
                except (KeyError, TypeError, AttributeError):
                    continue
            if sections:
                rows.append({"eid": eid, "pii": pii, "sections": sections})
        found_piis = {r["pii"] for r in rows}
        print(f"  After internal comp_text: {len(rows)} papers total")
    except Exception as e:
        print(f"  internal comp_text failed: {e}")

# ── 4c. XML fallback disabled — text quality too low for Stage 2 embeddings ───
# internal XML uses raw tag stripping which produces noisy text (figures, tables,
# reference labels). XML fallback adds no real coverage for the remaining papers.
if False and False:  # disabled
    found_piis = {r["pii"] for r in rows}
    remaining  = [p for p in all_piis if p not in found_piis]
    print(f"\nParsing XML from internal for {len(remaining)} remaining PIIs...")
    try:
        import re
        ft_xml = (
            spark.table(FT_XML)
            .filter(F("PII").isin(remaining))
            .select(F("PII").alias("key"), "xml")
            .toPandas()
        )
        def xml_to_sections(xml_str):
            if not xml_str:
                return []
            # Extract text between paragraph tags (simple heuristic)
            paras = re.findall(r'<para[^>]*>(.*?)</para>', xml_str, re.DOTALL)
            if not paras:
                # Fall back to any text-bearing elements
                paras = re.findall(r'<(?:p|sec|body)[^>]*>(.*?)</(?:p|sec|body)>', xml_str, re.DOTALL)
            cleaned = []
            for p in paras:
                text = re.sub(r'<[^>]+>', ' ', p).strip()
                text = re.sub(r'\s+', ' ', text)
                if len(text) >= MIN_PARA_LEN:
                    cleaned.append(text)
            return cleaned
        n_before = len(rows)
        for _, row in ft_xml.iterrows():
            pii  = str(row["key"])
            eid  = pii_to_eid.get(pii)
            secs = xml_to_sections(row.get("xml", ""))
            if secs:
                rows.append({"eid": eid, "pii": pii, "sections": secs})
        print(f"  XML parsed: {len(rows) - n_before} additional papers")
        print(f"  Total papers: {len(rows)}")
    except Exception as e:
        print(f"  XML parsing failed: {e}")

print(f"\nFinal: {len(rows)} papers with usable text")

# ── 5. Save ───────────────────────────────────────────────────────────────────
out = pl.DataFrame({
    "eid":      [r["eid"]      for r in rows],
    "pii":      [r["pii"]      for r in rows],
    "sections": [r["sections"] for r in rows],
})
out.write_parquet(OUT_PARQUET)
print(f"\nSaved {len(out)} papers → {OUT_PARQUET}")

# ── 6. Coverage report ────────────────────────────────────────────────────────
found_eids   = set(out["eid"].to_list())
missing      = [
    {"eid": e, "pii": eid_to_pii.get(e, "unknown")}
    for e in all_eids if e not in found_eids
]
coverage = {
    "n_total":   len(all_eids),
    "n_found":   len(found_eids),
    "pct_found": round(len(found_eids) / len(all_eids) * 100, 1),
    "n_missing": len(missing),
    "missing":   missing,
}
with open(OUT_COV, "w") as f:
    json.dump(coverage, f, indent=2)

print(f"\nCoverage: {coverage['n_found']}/{coverage['n_total']} "
      f"({coverage['pct_found']}%)")
if missing:
    print(f"Missing {len(missing)} papers — see {OUT_COV}")
    print("Forward the 'missing' list to the data team to populate the S3 bucket.")
    print("First 5 missing:")
    for m in missing[:5]:
        print(f"  EID {m['eid']}  PII {m['pii']}")
else:
    print("Full coverage — all PaperMill papers found.")

print("\nDone.")
