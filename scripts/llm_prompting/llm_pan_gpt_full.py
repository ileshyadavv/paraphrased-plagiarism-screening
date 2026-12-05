"""
Stage 3 — LLM baselines: GPT-5.4 and GPT-5.4-mini on PAN 2025 (50K stratified subsample).

Runs 4 experiments (2 models × 2 paradigms); skips any already completed.
Each experiment is checkpointed every 5,000 pairs and resumes automatically.

  Model         Paradigm  Out file
  gpt-5.4       zeroshot  llm-pan-gpt54-50k-simple-zeroshot-results.json
  gpt-5.4       fewshot   llm-pan-gpt54-50k-simple-fewshot-results.json
  gpt-5.4-mini  zeroshot  llm-pan-gpt54mini-50k-simple-zeroshot-results.json
  gpt-5.4-mini  fewshot   llm-pan-gpt54mini-50k-simple-fewshot-results.json

50K pairs: 25K pos (8,334 simple + 8,333 medium + 8,333 hard) + 25K neg (random).
Stratified by obfuscation level per supervisor recommendation; seed=42.
PAN demo examples drawn from DEMO_SEED=99 pool.

Run: .venv/bin/python3 scripts/llm_prompting/llm_pan_gpt_full.py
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

PAN_PATH    = "data/results/stage3/pan2025_val_50k_stratified.parquet"
RESULTS_DIR = "data/results/stage3"
API_VERSION = "2025-04-01-preview"
MAX_CHARS   = 2000
EX_CHARS    = 400
MAX_RETRIES = 6
CKPT_EVERY  = 5_000
DEMO_SEED   = 99

SYSTEM = "Determine whether the QUERY paragraph is a paraphrase of the SOURCE paragraph. Answer with a single word: yes or no."

# (deployment_name, slug_for_filename, n_workers)
DEPLOYMENTS = [
    ("gpt-5.4",      "gpt54",     15),
    ("gpt-5.4-mini", "gpt54mini", 20),
]
PARADIGMS = ["zeroshot", "fewshot"]

pan_df  = pl.read_parquet(PAN_PATH)
y_test  = pan_df["label"].to_numpy()
texts_q = pan_df["query_text"].to_list()
texts_s = pan_df["source_text"].to_list()
print(f"Stratified 50K PAN: {len(pan_df):,} pairs  pos={int(y_test.sum()):,}")

demo_pos  = pan_df.filter(pl.col("label") == 1).sample(n=3, seed=DEMO_SEED, shuffle=True)
demo_neg  = pan_df.filter(pl.col("label") == 0).sample(n=2, seed=DEMO_SEED, shuffle=True)
demo_rows = list(demo_pos.iter_rows(named=True)) + list(demo_neg.iter_rows(named=True))
EXAMPLES  = "\n\n".join([
    f"SOURCE: {demo_rows[0]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[0]['query_text'][:EX_CHARS]}\nAnswer: yes",
    f"SOURCE: {demo_rows[3]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[3]['query_text'][:EX_CHARS]}\nAnswer: no",
    f"SOURCE: {demo_rows[1]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[1]['query_text'][:EX_CHARS]}\nAnswer: yes",
    f"SOURCE: {demo_rows[4]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[4]['query_text'][:EX_CHARS]}\nAnswer: no",
    f"SOURCE: {demo_rows[2]['source_text'][:EX_CHARS]}\nQUERY: {demo_rows[2]['query_text'][:EX_CHARS]}\nAnswer: yes",
])


def make_client(deployment):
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
            request_timeout=60,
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
        request_timeout=60,
    )


def classify_pair(idx, client, paradigm):
    if paradigm == "fewshot":
        prompt = (f"Here are examples:\n\n{EXAMPLES}\n\n"
                  f"Now classify:\n\nSOURCE: {texts_s[idx][:MAX_CHARS]}\n"
                  f"QUERY: {texts_q[idx][:MAX_CHARS]}\nAnswer:")
    else:
        prompt = (f"SOURCE:\n{texts_s[idx][:MAX_CHARS]}\n\n"
                  f"QUERY:\n{texts_q[idx][:MAX_CHARS]}\n\nAnswer:")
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
            return idx, pred, prob, None
        except Exception as e:
            if any(k in str(e) for k in ("429", "503", "timeout", "rate")):
                time.sleep(min((2 ** attempt) + random.uniform(0, 1), 60))
                continue
            return idx, 0, 0.0, str(e)
    return idx, 0, 0.0, "max_retries_exceeded"


for deployment, slug, n_workers in DEPLOYMENTS:
    for paradigm in PARADIGMS:
        out_fname  = f"llm-pan-{slug}-50k-simple-{paradigm}-results.json"
        ckpt_fname = f"llm-pan-{slug}-50k-simple-{paradigm}-checkpoint.json"
        out_path   = os.path.join(RESULTS_DIR, out_fname)
        ckpt_path  = os.path.join(RESULTS_DIR, ckpt_fname)

        if os.path.exists(out_path):
            print(f"\n[skip] {deployment} {paradigm} — {out_fname} already exists")
            continue

        print(f"\n=== {deployment}  {paradigm}  (50K stratified PAN, {len(pan_df):,} pairs) ===")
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
        print(f"  Pending: {len(pending):,}  Workers: {n_workers}")

        client = make_client(deployment)
        completed_since_ckpt = 0

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(classify_pair, i, client, paradigm): i for i in pending}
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

        preds  = np.array([p if p is not None else 0 for p in preds])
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
            "model":           deployment,
            "provider":        "Azure OpenAI",
            "paradigm":        f"{deployment} simple {paradigm} — PAN 2025 50K stratified subsample",
            "dataset":         "PAN 2025 50K stratified subsample (seed=42)",
            "n_pairs":         len(y_test),
            "n_pos":           int(y_test.sum()),
            "n_pairs_full":    447400,
            "f1_macro":        round(f1_mac, 4),
            "f1_positive":     round(f1_pos, 4),
            "pr_auc":          round(prauc, 4),
            "n_pos_predicted": n_pos,
            "api_errors":      len(errors),
            "by_obfuscation":  obfusc,
            "note": ("50K stratified subsample: 8334 simple + 8333 medium + 8333 hard positives + 25K negatives. "
                     "Equal-thirds obfuscation stratification per supervisor recommendation. "
                     "PR-AUC from real logprobs via Azure OpenAI."),
        }
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  Saved → {out_path}")
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

print("\nAll GPT full PAN experiments done.")
