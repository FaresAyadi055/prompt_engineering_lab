from datasets import load_dataset
import json, random

random.seed(42)

triviaqa = load_dataset("trivia_qa", "rc.nocontext", split="validation")
triviaqa_sample = triviaqa.shuffle(seed=42).select(range(100))

medqa = load_dataset("medmcqa", split="train")
medqa_sample = medqa.shuffle(seed=42).select(range(100))

arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
arc_sample = arc.shuffle(seed=42).select(range(100))

def normalise_triviaqa(row):
    return {"id": row["question_id"], "question": row["question"],
            "correct_answer": row["answer"]["aliases"]}

def normalise_medqa(row):
    opts = [row["opa"], row["opb"], row["opc"], row["opd"]]
    return {"id": str(row["id"]), "question": row["question"],
            "correct_answer": opts[row["cop"]]}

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
