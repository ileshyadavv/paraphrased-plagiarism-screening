# PlagBench — Multi-Type Plagiarism Benchmark

## Source

Paper: Lee et al. (NAACL 2025). ACL Anthology: 2025.naacl-long.384  
GitHub: https://github.com/Brit7777/plagbench  
Full dataset access: contact brit7460@gmail.com (evaluation set is public)

## What is in this directory

`plagbench_eval.csv` — 1,080 evaluation pairs (public). Tracked in Git.

The full dataset (46,500 pairs) requires contacting the authors.

## Schema

| Column | Description |
|--------|-------------|
| `source_doc` | Original text |
| `susp_doc` | Plagiarised/non-plagiarised text |
| `generation` | LLM: Input.gpt3 / Input.gpt4 / Input.llama |
| `genre` | Domain: ref_sci_gen / ref_tldr / ref_roct |
| `plagiarism_type` | verbatim / paraphrase / summary (empty for negatives) |
| `label` | yes (plagiarism) / no (not plagiarism) |

## Statistics (evaluation set)

- Total rows: 1,080
- Positive (label=yes): 540 (50%)
- Negative (label=no): 540 (50%)
- Plagiarism types: 180 verbatim + 180 paraphrase + 180 summary
- LLMs: 360 GPT-3.5 Turbo + 360 GPT-4 Turbo + 360 Llama-2-70b
- Genres: 360 ref_sci_gen (scientific) + 360 ref_tldr (news) + 360 ref_roct (narrative)
- Mean source text length: 592 chars
- Mean susp text length: 582 chars
- Has paired structure: YES — source_doc and susp_doc are aligned

## Pipeline applicability

- Stage 1: No (no reference list data)
- Stage 2: No (source-document alignment not annotated at passage level)
- Stage 3: YES — pairwise (source_doc, susp_doc, label) format matches pipeline input
- Stage 4: YES — document-level risk score can be evaluated

## Important notes

1. Our Stage 3 classifier is trained for paraphrase detection only. Results must be
   reported per plagiarism_type separately:
   - paraphrase: in-distribution — expect highest F1
   - verbatim: should score high (exact copies are a superset of paraphrase)
   - summary: out-of-distribution — expect lower recall

2. Genre breakdown matters: ref_sci_gen is in-distribution (scientific domain matches
   Fake Papers/PaperMill); ref_tldr and ref_roct are out-of-distribution.

3. The evaluation set is small (1,080 rows). Use bootstrap CIs for significance.
