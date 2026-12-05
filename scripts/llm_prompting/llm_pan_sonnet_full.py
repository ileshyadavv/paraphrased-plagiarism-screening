"""
Stage 3 — LLM baselines: Claude Sonnet 4.6 on PAN 2025 (50K stratified subsample).

Runs zeroshot then fewshot; skips any already completed. Both experiments are
checkpointed every 5,000 pairs and resume automatically on restart.

  Paradigm  Out file
  zeroshot  llm-pan-sonnet-50k-simple-zeroshot-results.json
  fewshot   llm-pan-sonnet-50k-simple-fewshot-results.json

50K pairs: 25K pos (8,334 simple + 8,333 medium + 8,333 hard) + 25K neg (random).
Stratified by obfuscation level per supervisor recommendation; seed=42.

Verbalized confidence ("yes 0.87" / "no 0.12") enables PR-AUC computation on
Bedrock endpoints without logprob access. Probabilities are checkpointed so
PR-AUC is recoverable on resume.

N_WORKERS=10; exponential backoff handles throttling.
PAN demo examples drawn from DEMO_SEED=99 pool.

Run: .venv/bin/python3 scripts/llm_prompting/llm_pan_sonnet_full.py
Requires: aws sso login --sso-session my-sso-profile
"""
import json, os, time, random, botocore.exceptions
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3, numpy as np, polars as pl
from sklearn.metrics import f1_score, average_precision_score

PAN_PATH    = "data/results/stage3/pan2025_val_50k_stratified.parquet"
RESULTS_DIR = "data/results/stage3"
MODEL_ID    = "eu.anthropic.claude-sonnet-4-6"
REGION      = "eu-west-1"
AWS_PROFILE = "my-aws-profile"
N_WORKERS   = 10
MAX_CHARS   = 2000
EX_CHARS    = 400
MAX_RETRIES = 6
CKPT_EVERY  = 5_000
DEMO_SEED   = 99

SYSTEM = (
    "Determine whether the QUERY paragraph is a paraphrase of the SOURCE paragraph. "
    "Reply on one line with your answer (yes or no) followed by a space and your "
    "confidence from 0.00 to 1.00. Example format: yes 0.92"
)

pan_df  = pl.read_parquet(PAN_PATH)
y_test  = pan_df["label"].to_numpy()
texts_q = pan_df["query_text"].to_list()
texts_s = pan_df["source_text"].to_list()
print(f"Stratified 50K PAN: {len(pan_df):,} pairs  pos={int(y_test.sum()):,}")

demo_pos  = pan_df.filter(pl.col("label") == 1).sample(n=3, seed=DEMO_SEED, shuffle=True)
demo_neg  = pan_df.filter(pl.col("label") == 0).sample(n=2, seed=DEMO_SEED, shuffle=True)
demo_rows = list(demo_pos.iter_rows(named=True)) + list(demo_neg.iter_rows(named=True))
EXAMPLES  = "\n\n".join([
    f"SOURCE: {demo_rows[0]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[0]['query_text'][:EX_CHARS]}\nAnswer: yes 0.95",
    f"SOURCE: {demo_rows[3]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[3]['query_text'][:EX_CHARS]}\nAnswer: no 0.05",
    f"SOURCE: {demo_rows[1]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[1]['query_text'][:EX_CHARS]}\nAnswer: yes 0.95",
    f"SOURCE: {demo_rows[4]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[4]['query_text'][:EX_CHARS]}\nAnswer: no 0.05",
    f"SOURCE: {demo_rows[2]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[2]['query_text'][:EX_CHARS]}\nAnswer: yes 0.95",
])

session = boto3.Session(profile_name=AWS_PROFILE)
bedrock = session.client("bedrock-runtime", region_name=REGION)

EXPERIMENTS = [
    ("zeroshot", "llm-pan-sonnet-50k-simple-zeroshot-results.json",
                 "llm-pan-sonnet-50k-simple-zeroshot-checkpoint.json"),
    ("fewshot",  "llm-pan-sonnet-50k-simple-fewshot-results.json",
                 "llm-pan-sonnet-50k-simple-fewshot-checkpoint.json"),
]


def classify_pair(idx, paradigm):
    if paradigm == "fewshot":
        prompt = (f"Here are examples:\n\n{EXAMPLES}\n\n"
                  f"Now classify:\n\nSOURCE: {texts_s[idx][:MAX_CHARS]}\n"
                  f"QUERY: {texts_q[idx][:MAX_CHARS]}\nAnswer:")
    else:
        prompt = f"SOURCE:\n{texts_s[idx][:MAX_CHARS]}\n\nQUERY:\n{texts_q[idx][:MAX_CHARS]}\n\nAnswer:"
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 15, "temperature": 0.0,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": prompt}],
    })
    for attempt in range(MAX_RETRIES):
        try:
            resp = bedrock.invoke_model(body=body, modelId=MODEL_ID,
                                        contentType="application/json",
                                        accept="application/json")
            text = json.loads(resp["body"].read())["content"][0]["text"].strip().lower()
            words = text.split()
            pred = 1 if (words and words[0].startswith("yes")) else 0
            try:
                raw_conf = float(words[1]) if len(words) > 1 else 0.5
                raw_conf = max(0.0, min(1.0, raw_conf))
                # Convert "confidence in answer" → P(positive):
                # "yes 0.87" → 0.87;  "no 0.87" → 1−0.87 = 0.13
                prob = raw_conf if pred == 1 else (1.0 - raw_conf)
            except (ValueError, IndexError):
                prob = float(pred)
            return idx, pred, prob, None
        except botocore.exceptions.ClientError as e:
            code = e.response["Error"]["Code"]
            if code in ("ThrottlingException", "ServiceUnavailableException",
                        "ModelTimeoutException", "TooManyRequestsException"):
                time.sleep(min((2 ** attempt) + random.uniform(0, 1), 60))
                continue
            return idx, 0, 0.0, str(e)
        except Exception as e:
            return idx, 0, 0.0, str(e)


for paradigm, out_fname, ckpt_fname in EXPERIMENTS:
    out_path  = os.path.join(RESULTS_DIR, out_fname)
    ckpt_path = os.path.join(RESULTS_DIR, ckpt_fname)

    if os.path.exists(out_path):
        print(f"\n[skip] {paradigm} — {out_fname} already exists")
        continue

    print(f"\n=== {paradigm} (full PAN, {len(pan_df):,} pairs, {N_WORKERS} workers) ===")
    preds  = [None] * len(y_test)
    probs  = [None] * len(y_test)
    errors = {}

    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            ckpt = json.load(f)
        for k, v in ckpt["preds"].items():
            preds[int(k)] = v
        for k, v in ckpt.get("probs", {}).items():
            probs[int(k)] = v
        errors = ckpt.get("errors", {})
        done_count = sum(1 for p in preds if p is not None)
        print(f"  Resuming: {done_count:,}/{len(y_test):,} done")
    else:
        done_count = 0
        print("  Starting fresh")

    pending = [i for i, p in enumerate(preds) if p is None]
    print(f"  Pending: {len(pending):,}  Workers: {N_WORKERS}")

    completed_since_ckpt = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(classify_pair, i, paradigm): i for i in pending}
        for fut in as_completed(futures):
            idx, pred, prob, err = fut.result()
            preds[idx] = pred
            probs[idx] = prob
            if err:
                errors[str(idx)] = err
            done_count += 1
            completed_since_ckpt += 1
            if done_count % 5000 == 0:
                print(f"  {done_count:,}/{len(y_test):,}  errors={len(errors)}")
            if completed_since_ckpt >= CKPT_EVERY:
                with open(ckpt_path, "w") as f:
                    json.dump({"preds": {str(i): p for i, p in enumerate(preds) if p is not None},
                               "probs": {str(i): p for i, p in enumerate(probs) if p is not None},
                               "errors": errors}, f)
                completed_since_ckpt = 0

    preds  = np.array([p if p is not None else 0   for p in preds])
    probs  = np.array([p if p is not None else 0.5 for p in probs])
    f1_mac = float(f1_score(y_test, preds, average="macro", zero_division=0))
    f1_pos = float(f1_score(y_test, preds, zero_division=0))
    prauc  = float(average_precision_score(y_test, probs))
    n_pos  = int(preds.sum())
    print(f"\n  F1-macro={f1_mac:.4f}  F1-pos={f1_pos:.4f}  PR-AUC={prauc:.4f}  "
          f"n_pos={n_pos}  errors={len(errors)}")

    obfusc = {obf: {"f1_macro": round(float(f1_score(
                        y_test[(pan_df["obfuscation"] == obf).to_numpy()],
                        preds[(pan_df["obfuscation"] == obf).to_numpy()],
                        average="macro", zero_division=0)), 4),
                    "n": int((pan_df["obfuscation"] == obf).sum())}
              for obf in pan_df["obfuscation"].unique().to_list()}

    result = {
        "model":            MODEL_ID,
        "paradigm":         f"Claude Sonnet 4.6 simple {paradigm} — PAN 2025 50K stratified subsample",
        "dataset":          "PAN 2025 50K stratified subsample (seed=42)",
        "n_pairs":          len(y_test),
        "n_pos":            int(y_test.sum()),
        "n_pairs_full":     447400,
        "f1_macro":         round(f1_mac, 4),
        "f1_positive":      round(f1_pos, 4),
        "pr_auc":           round(prauc, 4),
        "n_pos_predicted":  n_pos,
        "api_errors":       len(errors),
        "by_obfuscation":   obfusc,
        "note": ("50K stratified subsample: 8334 simple + 8333 medium + 8333 hard positives + 25K negatives. "
                 "Equal-thirds obfuscation stratification per supervisor recommendation. "
                 "PR-AUC from verbalized confidence (yes 0.87 / no 0.12 format)."),
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved → {out_path}")
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

print("\nAll Sonnet full PAN experiments done.")
