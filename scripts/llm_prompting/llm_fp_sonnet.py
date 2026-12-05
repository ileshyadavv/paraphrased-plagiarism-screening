"""
Stage 3 — LLM baselines: Claude Sonnet 4.6, all FP paradigms.

Runs 3 experiments in order; skips any whose output file already exists.

  Experiment          Out file
  v1_zeroshot         llm-fp-sonnet-v1-zeroshot-results.json        [done, skip]
  simple_zeroshot     llm-fp-sonnet-simple-zeroshot-results.json
  simple_fewshot      llm-fp-sonnet-simple-fewshot-results.json

Simple paradigm uses verbalized confidence ("yes 0.87" / "no 0.12") so that
PR-AUC can be computed on Bedrock endpoints that do not expose token logprobs.
v1 experiments remain binary-only (CoT, long output, already complete).

N_WORKERS=10 (up from 5); exponential backoff handles any throttling.

Run: .venv/bin/python3 scripts/llm_prompting/llm_fp_sonnet.py
Requires: aws sso login --sso-session my-sso-profile
"""
import json, os, time, random, botocore.exceptions
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3, numpy as np, polars as pl
from sklearn.metrics import f1_score, average_precision_score

TEST_PATH   = "data/results/stage3/test.parquet"
VAL_PATH    = "data/results/stage3/val.parquet"
RESULTS_DIR = "data/results/stage3"
MODEL_ID    = "eu.anthropic.claude-sonnet-4-6"
REGION      = "eu-west-1"
AWS_PROFILE = "my-aws-profile"
N_WORKERS   = 10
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


def classify_pair(i, paradigm):
    if paradigm == "v1_zeroshot":
        system, max_tokens = V1_SYSTEM, 150
        prompt = (f"SOURCE:\n{texts_s[i][:1200]}\n\nQUERY:\n{texts_q[i][:1200]}\n\n"
                  "Before answering, briefly identify:\n"
                  "1. The key scientific claims in SOURCE\n"
                  "2. The key scientific claims in QUERY\n"
                  "3. Whether QUERY expresses the same meaning with different wording\n\n"
                  "Then answer with exactly one word on the final line: yes or no")
    elif paradigm == "simple_fewshot":
        system, max_tokens = SIMPLE_SYSTEM, 15
        prompt = (f"Here are examples:\n\n{SIMPLE_EXAMPLES}\n\n"
                  f"Now classify:\n\nSOURCE: {texts_s[i][:2000]}\nQUERY: {texts_q[i][:2000]}\nAnswer:")
    else:
        system, max_tokens = SIMPLE_SYSTEM, 15
        prompt = f"SOURCE:\n{texts_s[i][:2000]}\n\nQUERY:\n{texts_q[i][:2000]}\n\nAnswer:"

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
            if paradigm == "v1_zeroshot":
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
    ("v1_zeroshot",     "llm-fp-sonnet-v1-zeroshot-results.json"),
    ("simple_zeroshot", "llm-fp-sonnet-simple-zeroshot-results.json"),
    ("simple_fewshot",  "llm-fp-sonnet-simple-fewshot-results.json"),
]

for paradigm, fname in EXPERIMENTS:
    out_path = os.path.join(RESULTS_DIR, fname)
    if os.path.exists(out_path):
        print(f"\n[skip] {paradigm} — {fname} already exists")
        continue
    print(f"\n=== {paradigm} (n_workers={N_WORKERS}) ===")
    preds, probs, errors = [0] * len(y_test), [0.5] * len(y_test), 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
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
    result = {
        "model":             MODEL_ID,
        "paradigm":          f"Claude Sonnet {paradigm}",
        "n_pos_true":        n_pos_true,
        "n_pos_predicted":   n_pos,
        "overpredict_ratio": overpredict_ratio,
        "f1_macro":          round(f1_mac, 4),
        "f1_positive":       round(f1_pos, 4),
        "api_errors":        errors,
    }
    if paradigm != "v1_zeroshot":
        result["pr_auc"] = round(prauc, 4)
        result["note"] = "PR-AUC from verbalized confidence (yes 0.87 / no 0.12 format)."
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved → {out_path}")

print("\nAll Sonnet FP experiments done.")
