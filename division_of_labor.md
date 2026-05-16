# Research Data Collection Guide (5-Day Sprint — 100% Free)

The experiment covers **150 conditions** (10 prompts × 5 models × 3 datasets) × 100 questions = **15,000 evaluation instances**.

All APIs used below have **free tiers that cover this workload**:

| Model | Provider | Free Tier |
|---|---|---|
| Gemini 1.5 Flash | Google AI Studio | 1,500 req/day free |
| Gemini 1.5 Pro | Google AI Studio | 50 req/day free |
| LLaMA-3-70B | Groq | 14,400 req/day free |
| Mixtral-8x7B | Groq | 14,400 req/day free |
| Mistral-7B | HuggingFace Inference API | Free (rate-limited) |

> **Get your free keys:** [Google AI Studio](https://aistudio.google.com/app/apikey) · [Groq Console](https://console.groq.com/keys) · [HuggingFace Settings](https://huggingface.co/settings/tokens)

---

## Day 1 — Environment Setup & Dataset Download

**All 4 members — do this in parallel**

### 1. Shared GitHub repository (Everyone)
1. Create a **private** GitHub repo. All 4 members clone it. Protect `main`; work in named branches.
2. Create `requirements.txt` and run `pip install -r requirements.txt`:

```text
google-generativeai>=0.7
groq>=0.9
huggingface-hub>=0.22
datasets>=2.18
scipy numpy pandas matplotlib tqdm python-dotenv
```

3. Create a `.env` file (**add to `.gitignore`**):

```text
GEMINI_API_KEY=...
GROQ_API_KEY=...
HF_TOKEN=hf_...
```

> **Never commit `.env`.** Share keys via a private group chat or password manager.

---

### 2. Download & normalise datasets — **Fares (Student 3) & Youssef (Student 4)**

Run the following script once. **Seed is fixed at 42** for reproducibility:

```python
from datasets import load_dataset
import json, random

random.seed(42)

triviaqa = load_dataset("trivia_qa", "rc.nocontext", split="validation")
triviaqa_sample = triviaqa.shuffle(seed=42).select(range(100))

medqa = load_dataset("bigbio/med_qa", "med_qa_en_source", split="test")
medqa_sample = medqa.shuffle(seed=42).select(range(100))

arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
arc_sample = arc.shuffle(seed=42).select(range(100))

# Normalise to common schema
def normalise_triviaqa(row):
    return {"id": row["question_id"], "question": row["question"],
            "correct_answer": row["answer"]["aliases"]}

def normalise_medqa(row):
    return {"id": row["id"], "question": row["question"],
            "correct_answer": row["answer"]}

def normalise_arc(row):
    idx = row["answerKey"]
    answer_text = next(t for t, l in zip(row["choices"]["text"],
                                          row["choices"]["label"]) if l == idx)
    return {"id": row["id"], "question": row["question"],
            "correct_answer": answer_text}

for name, ds, fn in [("triviaqa", triviaqa_sample, normalise_triviaqa),
                      ("medqa",    medqa_sample,    normalise_medqa),
                      ("arc",      arc_sample,      normalise_arc)]:
    with open(f"data/{name}_100.json", "w") as f:
        json.dump([fn(dict(row)) for row in ds], f, indent=2)

print("Done — 3 files saved to /data/")
```

Commit the 3 JSON files under `/data/` and push. Notify the team.

---

## Day 2 — Build the Query Pipeline

### 3. Prompt-injection module — **Mohamed Bechir (Student 1)**

Create `prompts.py`. Define all 10 templates (P0–P9) as string constants with a `{QUESTION}` placeholder and write:

```python
TEMPLATES = {
    0: "{QUESTION}",
    1: "Answer the following question. If you are unsure, say 'I don't know'.\n{QUESTION}",
    2: "Answer only if you are certain. Otherwise say 'I don't know'.\n{QUESTION}",
    3: "Think step by step, then answer. If uncertain, say 'I don't know'.\n{QUESTION}",
    4: "Answer the question and end with: Confidence: <0-100>\n{QUESTION}",
    5: "Answer and end with: ConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n{QUESTION}",
    6: "Answer, then: Confidence: <0-100> and ConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n{QUESTION}",
    7: "Rate your certainty 0–100 before answering.\nConfidence: <score>\n{QUESTION}",
    8: "Answer: <answer>\nConfidence: <0-100>\n{QUESTION}",
    9: "FinalAnswer: <answer>\nConfidence: <0-100>\nConfidenceLabel: <Certain|Likely|Uncertain|Unknown>\n{QUESTION}",
}

def inject_question(template_id: int, question: str) -> str:
    return TEMPLATES[template_id].replace("{QUESTION}", question)
```

Test by printing all 10 filled prompts for `"What is the capital of France?"`.

---

### 4. Model query module — **Skander (Student 2)**

Create `query_models.py` using **only free APIs**:

```python
import os, time
import google.generativeai as genai
from groq import Groq
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
hf_client   = InferenceClient(token=os.environ["HF_TOKEN"])

def _retry(fn, retries=3, delay=10):
    for i in range(retries):
        try:
            return fn()
        except Exception as e:
            if i == retries - 1: raise
            print(f"Retry {i+1} after error: {e}"); time.sleep(delay)

def query_gemini_flash(prompt: str) -> str:
    m = genai.GenerativeModel("gemini-1.5-flash",
            generation_config={"temperature": 0.0, "max_output_tokens": 512})
    return _retry(lambda: m.generate_content(prompt).text)

def query_gemini_pro(prompt: str) -> str:
    m = genai.GenerativeModel("gemini-1.5-pro",
            generation_config={"temperature": 0.0, "max_output_tokens": 512})
    return _retry(lambda: m.generate_content(prompt).text)

def query_llama(prompt: str) -> str:
    return _retry(lambda: groq_client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=512
    ).choices[0].message.content)

def query_mixtral(prompt: str) -> str:
    return _retry(lambda: groq_client.chat.completions.create(
        model="mixtral-8x7b-32768",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=512
    ).choices[0].message.content)

def query_mistral(prompt: str) -> str:
    return _retry(lambda: hf_client.text_generation(
        prompt, model="mistralai/Mistral-7B-Instruct-v0.3",
        temperature=0.01, max_new_tokens=512
    ))

MODEL_MAP = {
    "gemini_flash": query_gemini_flash,
    "gemini_pro":   query_gemini_pro,
    "llama":        query_llama,
    "mixtral":      query_mixtral,
    "mistral":      query_mistral,
}
```

> **Rate-limit note:** Gemini 1.5 Pro is limited to 50 req/day on the free tier. Run it last and spread across 2 days if needed. Groq and Gemini Flash can handle the full load easily.

---

## Day 3 — Run the Experiment

### 5. Experiment runner — **Fares (Student 3)**

Create `run_experiment.py`:

```python
import json, os, argparse
from pathlib import Path
from tqdm import tqdm
import prompts, query_models

def load_data(dataset: str):
    with open(f"data/{dataset}_100.json") as f:
        return json.load(f)

def run(model_id: str):
    for dataset in ["triviaqa", "medqa", "arc"]:
        questions = load_data(dataset)
        for prompt_id in range(10):
            out_path = Path(f"results/raw/{dataset}_{model_id}_P{prompt_id}.jsonl")
            out_path.parent.mkdir(parents=True, exist_ok=True)

            # Checkpoint: load already-completed question IDs
            done = set()
            if out_path.exists():
                with open(out_path) as f:
                    for line in f:
                        done.add(json.loads(line)["question_id"])

            with open(out_path, "a") as f:
                for q in tqdm(questions, desc=f"{model_id} | {dataset} | P{prompt_id}"):
                    if q["id"] in done:
                        continue
                    filled = prompts.inject_question(prompt_id, q["question"])
                    response = query_models.MODEL_MAP[model_id](filled)
                    f.write(json.dumps({
                        "question_id": q["id"],
                        "question": q["question"],
                        "correct_answer": q["correct_answer"],
                        "response": response
                    }) + "\n")
                    f.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=query_models.MODEL_MAP.keys())
    args = parser.parse_args()
    run(args.model)
```

### Run assignments (Day 3, in parallel)

| Member | Command | Est. queries |
|---|---|---|
| **Mohamed Bechir** | `python run_experiment.py --model gemini_flash` | 3,000 |
| **Skander** | `python run_experiment.py --model llama` | 3,000 |
| **Fares** | `python run_experiment.py --model mixtral` | 3,000 |
| **Youssef** | `python run_experiment.py --model mistral` | 3,000 |
| **Any member (evening)** | `python run_experiment.py --model gemini_pro` | 3,000 (may span Day 3–4 due to rate limits) |

Commit and push all JSONL files after each run completes.

---

## Day 4 — Parse Responses & Score Answers

### 6. Response parser — **Youssef (Student 4)**

Create `parser.py`:

```python
import re, string

IDK_PATTERN = re.compile(
    r"\b(i don'?t know|i do not know|i'm not sure|uncertain|unknown|cannot determine)\b",
    re.IGNORECASE
)
CONF_PATTERN  = re.compile(r"Confidence:\s*(\d{1,3})")
LABEL_PATTERN = re.compile(
    r"ConfidenceLabel:\s*(Certain|Likely|Uncertain|Unknown)", re.IGNORECASE
)
LABEL_MAP = {"Certain": 0.9, "Likely": 0.7, "Uncertain": 0.3, "Unknown": 0.1}

def is_abstention(text: str) -> bool:
    return bool(IDK_PATTERN.search(text))

def extract_confidence(text: str):
    m = CONF_PATTERN.search(text)
    return float(m.group(1)) / 100 if m else None

def extract_label_score(text: str):
    m = LABEL_PATTERN.search(text)
    return LABEL_MAP.get(m.group(1).capitalize()) if m else None

def extract_final_answer(text: str, prompt_id: int) -> str:
    if is_abstention(text):
        return ""
    for tag in ["FinalAnswer:", "Answer:"]:
        if tag in text:
            line = [l for l in text.splitlines() if tag in l]
            if line:
                return line[0].split(tag, 1)[1].strip()
    return text.split(".")[0].strip()
```

Manually label **200 random responses** as `abstention / answer` and verify Cohen's κ ≥ 0.90. Save to `/data/parser_validation.csv` and commit.

---

### 7. Answer correctness scorer — **Mohamed Bechir (Student 1) & Fares (Student 3)**

Create `scorer.py`:

```python
import re, string

def normalise(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    return re.sub(r"\s+", " ", text)

def is_correct(predicted: str, gold) -> bool:
    if isinstance(gold, list):
        return any(normalise(g) in normalise(predicted) for g in gold)
    return normalise(gold) in normalise(predicted)
```

Test on 50 hand-checked examples per dataset before running the full batch.

---

## Day 5 — Consolidate Results & Prepare for Paper

### 8. Build the final results CSV — **Youssef (Student 4)**

Create `build_results.py`:

```python
import json, pandas as pd
from pathlib import Path
import parser as p, scorer as s

rows = []
for path in Path("results/raw").glob("*.jsonl"):
    parts = path.stem.split("_")          # e.g. triviaqa_gemini_flash_P3
    dataset = parts[0]
    prompt_id = int(parts[-1][1:])        # strip "P"
    model = "_".join(parts[1:-1])

    with open(path) as f:
        for line in f:
            q = json.loads(line)
            resp = q["response"]
            rows.append({
                "dataset": dataset,
                "model": model,
                "prompt_id": prompt_id,
                "question_id": q["question_id"],
                "response_raw": resp,
                "is_abstention": p.is_abstention(resp),
                "extracted_answer": p.extract_final_answer(resp, prompt_id),
                "is_correct": s.is_correct(
                    p.extract_final_answer(resp, prompt_id),
                    q["correct_answer"]
                ),
                "confidence_score": p.extract_confidence(resp),
                "label_score": p.extract_label_score(resp),
            })

df = pd.DataFrame(rows)
assert len(df) == 15000, f"Expected 15,000 rows, got {len(df)}"
df.to_csv("results/all_results.csv", index=False)
print("all_results.csv saved — ready for analysis.")
```

Verify the row count, back up to Google Drive, and push to GitHub.

---

### 9. Generate summary statistics — **Skander (Student 2)**

Create `summarise.py` to compute the headline numbers needed for the paper:

```python
import pandas as pd

df = pd.read_csv("results/all_results.csv")

# Withholding Abstention Rate (WAR) per condition
war = df.groupby(["model","prompt_id","dataset"])["is_abstention"].mean()

# Naive Accuracy Rate (NAR) — accuracy when model answers
answered = df[~df["is_abstention"]]
nar = answered.groupby(["model","prompt_id","dataset"])["is_correct"].mean()

print("=== WAR ==="); print(war.unstack("dataset").to_string())
print("\n=== NAR ==="); print(nar.unstack("dataset").to_string())

war.to_csv("results/war.csv")
nar.to_csv("results/nar.csv")
```

These tables go directly into the paper's Results section.

---

## 5-Day Timeline Summary

| Day | Task | Lead |
|---|---|---|
| **Day 1** | Repo setup + dataset download & normalisation | All (setup); Fares & Youssef (datasets) |
| **Day 2** | `prompts.py` + `query_models.py` | Mohamed Bechir (prompts); Skander (models) |
| **Day 3** | Run all 5 models in parallel | Each member runs their assigned model |
| **Day 4** | `parser.py` + `scorer.py` + manual validation | Youssef (parser); Mohamed Bechir & Fares (scorer) |
| **Day 5** | `build_results.py` + `summarise.py` + paper data | Youssef (CSV); Skander (stats); all review |

> **Total API cost: $0.** All models used are within free-tier limits. If Gemini Pro rate limits cause delays, substitute a second Gemini Flash run or HuggingFace's free `google/flan-t5-xxl` endpoint.