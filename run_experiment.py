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
