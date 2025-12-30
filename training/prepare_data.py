import os
import json
from datasets import load_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "..", "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

dataset = load_dataset(
    "medalpaca/medical_meadow_medical_flashcards",
    split="train"
)

def format_sample(x):
    return {
        "text": f"""### Question:
{x['instruction']}

### Answer:
{x['output']}"""
    }

dataset = dataset.map(format_sample, remove_columns=dataset.column_names)

out_path = os.path.join(OUT_DIR, "train.jsonl")

with open(out_path, "w", encoding="utf-8") as f:
    for row in dataset:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"✅ train.jsonl created at:\n{out_path}")
