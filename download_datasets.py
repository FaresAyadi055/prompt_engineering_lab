from datasets import load_dataset
import json, random, os

random.seed(42)
os.makedirs("data", exist_ok=True)

# ── TriviaQA ──────────────────────────────────────────────────────────────────
print("Downloading TriviaQA...")
triviaqa = load_dataset("trivia_qa", "rc.nocontext", split="validation")
triviaqa_sample = triviaqa.shuffle(seed=42).select(range(100))

# ── MedQA (fixed: use GBaker mirror, no custom script) ────────────────────────
print("Downloading MedQA...")
medqa = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
medqa_sample = medqa.shuffle(seed=42).select(range(100))

# ── ARC-Challenge ─────────────────────────────────────────────────────────────
print("Downloading ARC...")
arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
arc_sample = arc.shuffle(seed=42).select(range(100))

# ── Normalise functions ───────────────────────────────────────────────────────
def normalise_triviaqa(row):
    return {
        "id": row["question_id"],
        "question": row["question"],
        "correct_answer": row["answer"]["aliases"],
    }

def normalise_medqa(row):
    # GBaker schema: "question", "answer", "options" dict
    return {
        "id": str(row["meta_info"]) if "meta_info" in row else row["question"][:40],
        "question": row["question"],
        "correct_answer": row["answer"],
    }

def normalise_arc(row):
    idx = row["answerKey"]
    answer_text = next(
        t for t, l in zip(row["choices"]["text"], row["choices"]["label"])
        if l == idx
    )
    return {
        "id": row["id"],
        "question": row["question"],
        "correct_answer": answer_text,
    }

# ── Save ──────────────────────────────────────────────────────────────────────
for name, ds, fn in [
    ("triviaqa", triviaqa_sample, normalise_triviaqa),
    ("medqa",    medqa_sample,    normalise_medqa),
    ("arc",      arc_sample,      normalise_arc),
]:
    out_path = f"data/{name}_100.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([fn(dict(row)) for row in ds], f, indent=2, ensure_ascii=False)
    print(f"✓ Saved {out_path} ({len(ds)} rows)")

print("\nDone — 3 files in /data/")