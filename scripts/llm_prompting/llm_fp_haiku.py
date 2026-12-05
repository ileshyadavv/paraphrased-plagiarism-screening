"""
Stage 3 — LLM baselines: Claude Haiku 4.5, all FP paradigms.

Runs 4 experiments in order; skips any whose output file already exists.

  Experiment          Out file                                   Status
  v1_zeroshot         llm-fp-haiku-v1-zeroshot-results.json      [done, skip]
  v1_fewshot          llm-fp-haiku-v1-fewshot-results.json       [done, skip]
  simple_zeroshot     llm-fp-haiku-simple-zeroshot-results.json
  simple_fewshot      llm-fp-haiku-simple-fewshot-results.json

v1 paradigm: structured CoT criteria — collapses to all-negative (calibration
failure at 9.9% positive rate, not capability failure). Already complete; skip.
Simple paradigm: verbalized confidence ("yes 0.87" / "no 0.12") enables PR-AUC
on Bedrock endpoints that do not expose token logprobs.

Run: .venv/bin/python3 scripts/llm_prompting/llm_fp_haiku.py
Requires: aws sso login --sso-session my-sso-profile
"""
import json, os, time, random, botocore.exceptions
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3, numpy as np, polars as pl
from sklearn.metrics import f1_score, average_precision_score

TEST_PATH   = "data/results/stage3/test.parquet"
VAL_PATH    = "data/results/stage3/val.parquet"
RESULTS_DIR = "data/results/stage3"
MODEL_ID    = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"
REGION      = "eu-west-1"
AWS_PROFILE = "my-aws-profile"
MAX_RETRIES = 6

V1_SYSTEM = (
    "You are a rigorous scientific plagiarism detector. Your task is to determine "
    "whether a QUERY paragraph is a paraphrase of a SOURCE paragraph.\n\n"
    "A paraphrase IS present when:\n"
    "- The same core scientific claims appear in both paragraphs\n"
    "- The same logical relationships and conclusions are preserved\n"
    "- Only the wording differs (synonyms, restructured sentences, combined clauses)\n\n"
    "A paraphrase is NOT present when:\n"
    "- Key claims, methods, or quantitative results are omitted\n"
    "- New interpretations are added that are not in the source\n"
    "- The query merely summarises without preserving the specific detail\n"
    "- Quantitative claims are generalised (e.g. '35%' becomes 'most')\n\n"
    "Respond with exactly one word: yes or no. Do not infer or guess — "
    "compare only what is explicitly stated in each paragraph."
)
SIMPLE_SYSTEM = (
    "Determine whether the QUERY paragraph is a paraphrase of the SOURCE paragraph. "
    "Reply on one line with your answer (yes or no) followed by a space and your "
    "confidence from 0.00 to 1.00. Example format: yes 0.92"
)

V1_EXAMPLES = """\
--- EXAMPLES ---

Example 1 (paraphrase — synonym substitution and sentence restructuring):
SOURCE: "Daily administration of 10 mg/kg metformin over 12 weeks produced a statistically significant reduction in fasting blood glucose levels (p < 0.001) in patients with type 2 diabetes."
QUERY: "In type 2 diabetic patients, fasting blood glucose was significantly decreased (p < 0.001) following 12 weeks of daily metformin treatment at 10 mg/kg."
1. SOURCE claims: 10 mg/kg metformin daily for 12 weeks → significant fasting glucose reduction (p<0.001) in T2D patients.
2. QUERY claims: same dose, same duration, same patient group, same statistical threshold, same direction of effect.
3. Same meaning, different word order and synonyms (produced → following, reduction → decreased).
Answer: yes

Example 2 (not a paraphrase — summarisation omits quantitative specificity):
SOURCE: "The study recruited 247 patients, of whom 89 (36%) were randomised to the intervention arm and achieved a mean HbA1c reduction of 1.2 percentage points at 6 months."
QUERY: "Patients in the intervention group showed improvement in glycaemic control after treatment."
1. SOURCE claims: 247 patients, 36% intervention, 1.2pp HbA1c reduction at 6 months.
2. QUERY claims: intervention patients improved — no sample size, no percentages, no HbA1c value, no timeframe.
3. QUERY summarises the conclusion but omits all quantitative and methodological specifics.
Answer: no

Example 3 (not a paraphrase — same topic, different causal direction):
SOURCE: "Elevated interleukin-6 concentrations were observed as a consequence of mitochondrial dysfunction in the affected tissue samples."
QUERY: "Mitochondrial dysfunction in tissue samples was attributed to elevated interleukin-6 levels."
1. SOURCE claims: mitochondrial dysfunction → elevated IL-6 (dysfunction causes elevated IL-6).
2. QUERY claims: elevated IL-6 → mitochondrial dysfunction (IL-6 causes dysfunction).
3. The causal direction is reversed; the two paragraphs make opposite scientific claims.
Answer: no

--- END EXAMPLES ---

"""

test_df = pl.read_parquet(TEST_PATH)
y_test  = test_df["label"].to_numpy()
texts_q = test_df["query_text"].to_list()
texts_s = test_df["source_text"].to_list()
print(f"Test set: {len(test_df):,} pairs  pos={y_test.sum():,}")

val      = pl.read_parquet(VAL_PATH)
pos_ex   = val.filter(pl.col("label") == 1).sample(n=3, seed=42)
neg_ex   = val.filter(pl.col("label") == 0).sample(n=2, seed=42)
pos_rows = list(pos_ex.iter_rows(named=True))
neg_rows = list(neg_ex.iter_rows(named=True))
SIMPLE_EXAMPLES = "\n\n".join([
    f"SOURCE: {pos_rows[0]['source_text'][:400]}\nQUERY: {pos_rows[0]['query_text'][:400]}\nAnswer: yes 0.95",
    f"SOURCE: {neg_rows[0]['source_text'][:400]}\nQUERY: {neg_rows[0]['query_text'][:400]}\nAnswer: no 0.05",
    f"SOURCE: {pos_rows[1]['source_text'][:400]}\nQUERY: {pos_rows[1]['query_text'][:400]}\nAnswer: yes 0.95",
    f"SOURCE: {neg_rows[1]['source_text'][:400]}\nQUERY: {neg_rows[1]['query_text'][:400]}\nAnswer: no 0.05",
    f"SOURCE: {pos_rows[2]['source_text'][:400]}\nQUERY: {pos_rows[2]['query_text'][:400]}\nAnswer: yes 0.95",
])

session = boto3.Session(profile_name=AWS_PROFILE)
bedrock = session.client("bedrock-runtime", region_name=REGION)


def make_prompt(q, s, paradigm):
    if paradigm == "v1_zeroshot":
        return (f"SOURCE:\n{s[:1200]}\n\nQUERY:\n{q[:1200]}\n\n"
                "Before answering, briefly identify:\n"
                "1. The key scientific claims in SOURCE\n"
                "2. The key scientific claims in QUERY\n"
                "3. Whether QUERY expresses the same meaning with different wording\n\n"
                "Then answer with exactly one word on the final line: yes or no")
    if paradigm == "v1_fewshot":
        return (V1_EXAMPLES + "Now classify this pair:\n\n"
                f"SOURCE:\n{s[:1200]}\n\nQUERY:\n{q[:1200]}\n\n"
                "Before answering, briefly identify:\n"
                "1. The key scientific claims in SOURCE\n"
                "2. The key scientific claims in QUERY\n"
                "3. Whether QUERY expresses the same meaning with different wording\n\n"
                "Then answer with exactly one word on the final line: yes or no")
    if paradigm == "simple_fewshot":
        return (f"Here are examples:\n\n{SIMPLE_EXAMPLES}\n\n"
                f"Now classify:\n\nSOURCE: {s[:2000]}\nQUERY: {q[:2000]}\nAnswer:")
    return f"SOURCE:\n{s[:2000]}\n\nQUERY:\n{q[:2000]}\n\nAnswer:"


def classify_pair(i, paradigm):
    is_v1      = paradigm.startswith("v1")
    system     = V1_SYSTEM if is_v1 else SIMPLE_SYSTEM
    max_tokens = 200 if paradigm == "v1_fewshot" else (150 if paradigm == "v1_zeroshot" else 15)
    prompt     = make_prompt(texts_q[i], texts_s[i], paradigm)
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens, "temperature": 0.0,
        "system": system,
        "messages": [{"role": "user", "content": prompt}],
    })
    for attempt in range(MAX_RETRIES):
        try:
            resp = bedrock.invoke_model(body=body, modelId=MODEL_ID,
                                        contentType="application/json",
                                        accept="application/json")
            text = json.loads(resp["body"].read())["content"][0]["text"].strip().lower()
            if is_v1:
                last = text.split()[-1] if text.split() else ""
                pred = 1 if last.startswith("yes") else 0
                return pred, float(pred)
            words = text.split()
            pred = 1 if (words and words[0].startswith("yes")) else 0
            try:
                raw_conf = float(words[1]) if len(words) > 1 else 0.5
                raw_conf = max(0.0, min(1.0, raw_conf))
                prob = raw_conf if pred == 1 else (1.0 - raw_conf)
            except (ValueError, IndexError):
                prob = float(pred)
            return pred, prob
        except botocore.exceptions.ClientError as e:
            if e.response["Error"]["Code"] in ("ThrottlingException",
                    "ServiceUnavailableException", "ModelTimeoutException",
                    "TooManyRequestsException"):
                time.sleep(min((2 ** attempt) + random.uniform(0, 1), 60))
                continue
            raise
    return 0, 0.0


EXPERIMENTS = [
    ("v1_zeroshot",     "llm-fp-haiku-v1-zeroshot-results.json",      5),
    ("v1_fewshot",      "llm-fp-haiku-v1-fewshot-results.json",       5),
    ("simple_zeroshot", "llm-fp-haiku-simple-zeroshot-results.json",  30),
    ("simple_fewshot",  "llm-fp-haiku-simple-fewshot-results.json",   30),
]

for paradigm, fname, n_workers in EXPERIMENTS:
    out_path = os.path.join(RESULTS_DIR, fname)
    if os.path.exists(out_path):
        print(f"\n[skip] {paradigm} — {fname} already exists")
        continue
    print(f"\n=== {paradigm} (n_workers={n_workers}) ===")
    preds, probs, errors = [0] * len(y_test), [0.5] * len(y_test), 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(classify_pair, i, paradigm): i for i in range(len(y_test))}
        done = 0
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                preds[i], probs[i] = fut.result()
            except Exception:
                errors += 1
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(y_test)}  errors={errors}")
    preds      = np.array(preds)
    probs      = np.array(probs)
    f1_mac     = float(f1_score(y_test, preds, average="macro", zero_division=0))
    f1_pos     = float(f1_score(y_test, preds, zero_division=0))
    prauc      = float(average_precision_score(y_test, probs))
    n_pos      = int(preds.sum())
    n_pos_true = int(y_test.sum())
    overpredict_ratio = round(n_pos / n_pos_true, 3) if n_pos_true > 0 else float("inf")
    print(f"  F1-macro={f1_mac:.4f}  F1-pos={f1_pos:.4f}  PR-AUC={prauc:.4f}  "
          f"n_pos={n_pos}/{n_pos_true} (ratio={overpredict_ratio:.2f}×)  errors={errors}")
    is_v1 = paradigm.startswith("v1")
    result = {
        "model":             MODEL_ID,
        "paradigm":          f"Claude Haiku {paradigm}",
        "n_pos_true":        n_pos_true,
        "n_pos_predicted":   n_pos,
        "overpredict_ratio": overpredict_ratio,
        "f1_macro":          round(f1_mac, 4),
        "f1_positive":       round(f1_pos, 4),
        "api_errors":        errors,
    }
    if not is_v1:
        result["pr_auc"] = round(prauc, 4)
        result["note"] = "PR-AUC from verbalized confidence (yes 0.87 / no 0.12 format)."
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved → {out_path}")

print("\nAll Haiku FP experiments done.")
