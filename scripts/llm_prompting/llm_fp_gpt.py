"""
Stage 3 — LLM baselines: GPT-5.4 and GPT-5.4-mini via Azure OpenAI, all FP paradigms.

Runs 4 experiments (2 models × 2 paradigms); skips any already completed.

  Model         Paradigm     Out file
  gpt-5.4       zeroshot     llm-gpt54-simple-results.json
  gpt-5.4       fewshot      llm-gpt54-fewshot-results.json
  gpt-5.4-mini  zeroshot     llm-gpt54mini-simple-results.json
  gpt-5.4-mini  fewshot      llm-gpt54mini-fewshot-results.json

Same minimal prompt and val-set examples as llm_fp_haiku.py / llm_fp_sonnet.py.

Run: .venv/bin/python3 scripts/llm_prompting/llm_fp_gpt.py
Requires: AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY in .env
"""
import json, math, os, time, random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
import numpy as np, polars as pl
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from sklearn.metrics import f1_score, average_precision_score

load_dotenv()

TEST_PATH   = "data/results/stage3/test.parquet"
VAL_PATH    = "data/results/stage3/val.parquet"
RESULTS_DIR = "data/results/stage3"
API_VERSION = "2025-04-01-preview"
MAX_CHARS   = 2000
EX_CHARS    = 400
MAX_RETRIES = 6
N_WORKERS   = 10

SYSTEM = "Determine whether the QUERY paragraph is a paraphrase of the SOURCE paragraph. Answer with a single word: yes or no."

test_df = pl.read_parquet(TEST_PATH)
y_test  = test_df["label"].to_numpy()
texts_q = test_df["query_text"].to_list()
texts_s = test_df["source_text"].to_list()
print(f"Test set: {len(test_df):,} pairs  pos={y_test.sum():,}")

val    = pl.read_parquet(VAL_PATH)
pos_ex = val.filter(pl.col("label") == 1).sample(n=3, seed=42)
neg_ex = val.filter(pl.col("label") == 0).sample(n=2, seed=42)
pos_rows = list(pos_ex.iter_rows(named=True))
neg_rows = list(neg_ex.iter_rows(named=True))
EXAMPLES = "\n\n".join([
    f"SOURCE: {pos_rows[0]['source_text'][:EX_CHARS]}\nQUERY: {pos_rows[0]['query_text'][:EX_CHARS]}\nAnswer: yes",
    f"SOURCE: {neg_rows[0]['source_text'][:EX_CHARS]}\nQUERY: {neg_rows[0]['query_text'][:EX_CHARS]}\nAnswer: no",
    f"SOURCE: {pos_rows[1]['source_text'][:EX_CHARS]}\nQUERY: {pos_rows[1]['query_text'][:EX_CHARS]}\nAnswer: yes",
    f"SOURCE: {neg_rows[1]['source_text'][:EX_CHARS]}\nQUERY: {neg_rows[1]['query_text'][:EX_CHARS]}\nAnswer: no",
    f"SOURCE: {pos_rows[2]['source_text'][:EX_CHARS]}\nQUERY: {pos_rows[2]['query_text'][:EX_CHARS]}\nAnswer: yes",
])

EXPERIMENTS = [
    ("gpt-5.4",      "zeroshot", "llm-gpt54-simple-results.json"),
    ("gpt-5.4",      "fewshot",  "llm-gpt54-fewshot-results.json"),
    ("gpt-5.4-mini", "zeroshot", "llm-gpt54mini-simple-results.json"),
    ("gpt-5.4-mini", "fewshot",  "llm-gpt54mini-fewshot-results.json"),
]


def make_client(deployment):
    # gpt-5.4-mini requires max_completion_tokens; gpt-5.4 uses max_tokens
    if "mini" in deployment:
        return AzureChatOpenAI(
            model=deployment,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=API_VERSION,
            max_completion_tokens=5,
            temperature=0.0,
            logprobs=True,
            top_logprobs=5,
        )
    return AzureChatOpenAI(
        model=deployment,
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=API_VERSION,
        max_tokens=5,
        temperature=0.0,
        logprobs=True,
        top_logprobs=5,
    )


def classify_pair(i, client, paradigm):
    if paradigm == "fewshot":
        prompt = (f"Here are examples:\n\n{EXAMPLES}\n\n"
                  f"Now classify:\n\nSOURCE: {texts_s[i][:MAX_CHARS]}\nQUERY: {texts_q[i][:MAX_CHARS]}\nAnswer:")
    else:
        prompt = f"SOURCE:\n{texts_s[i][:MAX_CHARS]}\n\nQUERY:\n{texts_q[i][:MAX_CHARS]}\n\nAnswer:"
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=prompt)])
            text = resp.content.strip().lower()
            pred = 1 if text.startswith("yes") else 0
            prob = float(pred)  # fallback if logprobs unavailable
            try:
                lp = resp.response_metadata["logprobs"]["content"][0]["top_logprobs"]
                lp_map = {x["token"].lower().strip(): x["logprob"] for x in lp}
                p_yes = math.exp(lp_map.get("yes", -20))
                p_no  = math.exp(lp_map.get("no",  -20))
                denom = p_yes + p_no
                if denom > 0:
                    prob = p_yes / denom
            except Exception:
                pass
            return pred, prob
        except Exception as e:
            if any(k in str(e) for k in ("429", "503", "timeout", "rate")):
                time.sleep(min((2 ** attempt) + random.uniform(0, 1), 60))
                continue
            raise
    return 0, 0.0


for deployment, paradigm, fname in EXPERIMENTS:
    out_path = os.path.join(RESULTS_DIR, fname)
    if os.path.exists(out_path):
        print(f"\n[skip] {deployment} {paradigm} — {fname} already exists")
        continue
    print(f"\n=== {deployment} {paradigm} ===")
    client = make_client(deployment)
    preds, probs, errors = [0] * len(y_test), [0.5] * len(y_test), 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(classify_pair, i, client, paradigm): i
                   for i in range(len(y_test))}
        done = 0
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                pred, prob = fut.result()
                preds[i] = pred
                probs[i] = prob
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
        "model":             deployment,
        "provider":          "Azure OpenAI",
        "paradigm":          f"{deployment} simple {paradigm}",
        "n_pos_true":        n_pos_true,
        "n_pos_predicted":   n_pos,
        "overpredict_ratio": overpredict_ratio,
        "f1_macro":          round(f1_mac, 4),
        "f1_positive":       round(f1_pos, 4),
        "pr_auc":            round(prauc, 4),
        "api_errors":        errors,
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved → {out_path}")

print("\nAll GPT FP experiments done.")
