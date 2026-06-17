# Downloads the AIME 2025 dataset from HuggingFace and saves it as a local JSON file.
import json
from datasets import load_dataset

# 1. Load the AIME 2025 dataset
# Note: 'opencompass/AIME2025' is a popular clean version
dataset = load_dataset("math-ai/aime25", split="test")

# 2. Convert the Hugging Face object into a standard Python list of dicts
aime_list = []
for row in dataset:
    aime_list.append({
        "id": row.get("id", ""),
        "question": row.get("problem", ""),
        "answer": row.get("answer", "")
    })

# 3. Save to JSON
with open("aime_2025.json", "w", encoding="utf-8") as f:
    json.dump(aime_list, f, indent=4, ensure_ascii=False)

print(f"Successfully saved {len(aime_list)} problems to aime_2025.json")