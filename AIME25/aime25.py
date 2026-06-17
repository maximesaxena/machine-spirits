# Queries Qwen3-14B (with and without reasoning) on AIME 2025 problems; records answers to CSV.
import pandas as pd
import numpy as np
import utils
import json  # Added for local loading
from utils import ModelManager, seed_everything, parse_json_reply

LOCAL_DATA_PATH = "aime_2025.json"

try:
    with open(LOCAL_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Successfully loaded {len(data)} problems from {LOCAL_DATA_PATH}")
except FileNotFoundError:
    print(f"Error: Could not find {LOCAL_DATA_PATH}. Make sure you scp it from your laptop!")
    exit()
# -----------------------------

prompt = """
Solve the following math problem step by step.

{}

Your response should be in the format:

{{"reasoning": "your reasoning here", "answer": answer here}}
"""

model_list = ["Qwen/Qwen3-14B", "Qwen/Qwen3-14B_no_reasoning"]
repeats = 10

# Note: We use len(data) dynamically in case the JSON has a different count than 30
cols = [f"question_{question}_agent_answer_{seed}" for question in range(len(data)) for seed in range(repeats)] + \
       [f"question_{question}_reasoning_{seed}" for question in range(len(data)) for seed in range(repeats)] + \
       [f"answer_{question}" for question in range(len(data))]

df = pd.DataFrame(index=model_list, columns=cols)

for model in model_list:
    for i, question in enumerate(data):
        for seed in range(repeats):
            # Check if this cell is already filled
            if not pd.isna(df.loc[model, f"question_{i}_agent_answer_{seed}"]):
                print(f"Skipping {model} question {i} seed {seed} as already done")
                continue
            
            try:
                # Use "problem" key from your JSON structure
                message = [{"role": "user", "content": prompt.format(question["question"])}]
                print(f"\n--- Model: {model} | Question: {i} | Seed: {seed} ---")
                
                seed_everything(seed)
                manager = ModelManager(device="cuda", seed=seed)
                manager.load_model(model)
                
                response = manager.generate(model_name=model, messages=message, temperature=1.0)

                print(response)
                
                reasoning, value = parse_json_reply(response)
                
                df.loc[model, f"question_{i}_agent_answer_{seed}"] = value
                df.loc[model, f"question_{i}_reasoning_{seed}"] = reasoning
                
                # Record the ground truth once
                if seed == 0:
                    df.loc[model, f"answer_{i}"] = question["answer"]
                
                # Periodically save progress to avoid losing data on cluster timeouts
                df.to_csv("aime25_checkpoint.csv")
                
            except Exception as e:
                print(f"Error processing {model} at question {i}: {e}")
                continue

df.to_csv("aime25_final.csv")
