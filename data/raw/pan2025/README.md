# PAN 2025 — Generated Plagiarism Detection Dataset

## Source

Zenodo record: https://zenodo.org/records/14969012  
Task overview paper: Greiner-Petter et al. (2025), arXiv:2510.06805  
Shared task: https://pan.webis.de/clef25/pan25-web/generated-plagiarism-detection.html

## What is in this directory

`00_spot_check/` + `00_spot_check_truth/` — **50 annotated document pairs (1.7 MB). Tracked in Git**
as a reproducible EDA sample. Used for Stage 2 cross-document retrieval evaluation (R@5=0.307).
- `00_spot_check/susp/`  — suspicious documents (.txt)
- `00_spot_check/src/`   — source documents (.txt)
- `00_spot_check/pairs`  — tab-delimited (suspicious, source) pair list
- `00_spot_check_truth/` — character-offset XML annotations

`02_validation/` — **Full validation set (321 MB). Gitignored — NOT tracked in Git.** Contains
7,975 suspicious docs + 7,949 source docs + 7,976 truth XMLs. This was processed on Databricks
into 447,400 balanced excerpt pairs for Stage 3 cross-dataset evaluation (RQ3.3).
If absent locally, re-extract from `pan25-generated-plagiarism-detection-validation.zip`.

`pan25-validation.zip` — The validation zip from Zenodo (**gitignored**). Present locally only.

The full train zip is not stored here — download from Zenodo if needed for fine-tuning.

**Where the processed data lives:**
- Stage 2 spot-check results: `data/results/stage2/pan2025_stage2_results.json` (GitHub)
- Stage 3 eval pairs (full 447K): `data/results/stage3/pan2025_val_pairs.parquet` (local, gitignored)
  and on DBFS: `dbfs:/FileStore/thesis/data/stage3/`

## Download instructions

1. Go to https://zenodo.org/records/14969012
2. Download:
   - `pan25-generated-plagiarism-detection-train.zip`      (~2.3 GB)
   - `pan25-generated-plagiarism-detection-validation.zip` (~321 MB)
   - `pan25-generated-plagiarism-detection-spot-check.zip` (1.7 MB, already extracted here)
3. Place the zips in this directory (`data/raw/pan2025/`)
4. Set `PAN_TRAIN_ZIP` and `PAN_VAL_ZIP` in `notebooks/analysis/01_eda.ipynb` accordingly

## Dataset structure (per split)

```
<split>/
  susp/    suspicious-documentXXXXXX.txt   arXiv paper with paraphrased passages
  src/     source-documentXXXXXX.txt        original arXiv source paper
  pairs                                     tab-delimited list of (susp, src) pairs
<split>_truth/
  suspicious-documentXXXXXX-source-documentXXXXXX.xml   character-offset annotations
```

## XML annotation format

```xml
<document reference="suspicious-document.txt">
  <feature name="about" similarity="0.981" severity="medium" llm="Mistral"
           prompt_tokens="19643" output_tokens="15724"/>
  <feature name="plagiarism" type="llm_prompted" llm="Mistral"
           this_offset="181"    this_length="2178"
           source_reference="source-document.txt"
           source_offset="45699" source_length="2721"
           obfuscation="simple"/>
</document>
```

Fields:
- `this_offset / this_length`: character span in suspicious document
- `source_offset / source_length`: corresponding span in source document
- `llm`: which model generated the paraphrase (DeepSeek-R1, Llama-3, Mistral)
- `obfuscation`: difficulty level (simple / medium / hard)
- `similarity`: document-level similarity score (0–1)
- `severity`: document-level plagiarism severity (low / medium / high)

## Key statistics (from EDA, spot-check + zip sampling)

| Split      | Suspicious docs | Source docs | Truth XMLs |
|------------|----------------|-------------|------------|
| train      | 60,759         | 60,592      | 62,160     |
| validation | 7,950          | 7,949       | 7,976      |
| spot-check | 50             | 50          | 50         |

Note: truth XML count slightly exceeds suspicious doc count because some
suspicious documents reference multiple source documents (patchwork plagiarism).

LLM distribution (spot-check): DeepSeek-R1 66%, Llama-3 19%, Mistral 15%  
Obfuscation distribution: simple 59%, medium 30%, hard 11%  
Mean plagiarised passages per document: 21.8  
Mean passage length: ~818 chars (suspicious), ~826 chars (source)  
Document similarity range: 0.953–0.994 (mean 0.981)
