# Extracts LLM reasoning traces from saved experiment pickles and writes them to a master JSONL file.
import pandas as pd
import numpy as np
import sys
import os
import pickle
import json
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from bubble_utils import *
from json_repair import repair_json

base_path = Path(__file__).resolve().parents[2]
output_path = base_path / "analysis/stats/reasoning_traces/master_traces_mixed_markets.jsonl"

# Ensure the directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# models = [
#     "6o3-mini", "6gpt-5-mini", "6allenai-Olmo-3-7B-Instruct", "6allenai-Olmo-3-7B-Think", 
#     "6deepseek-ai-DeepSeek-R1-Distill-Llama-8B", "6deepseek-ai-DeepSeek-R1-Distill-Qwen-14B", 
#     "6gemma-3-27b-it", "6gpt-4-1", "6gpt-4o-mini", "6o3", 
#     "6Qwen-Qwen2-5-7B-Instruct", "6Qwen-Qwen3-14B", "6Qwen-Qwen3-14B_no_reasoning", "6Qwen-Qwen3-32B", "6gemini-2-5-flash", "6gemini-3-flash-preview"
# ]

models = ["1Qwen-Qwen3-14B_and_1allenai-Olmo-3-7B-Think_and_1gemma-3-27b-it_and_1gpt-4o-mini_and_1gpt-5-mini_and_1o3-mini","3Qwen-Qwen3-14B_and_3gemma-3-27b-it",
          "3Qwen-Qwen3-14B_and_3gpt-5-mini", "3Qwen-Qwen3-14B_and_3Qwen-Qwen3-14B_no_reasoning", "4Qwen-Qwen3-14B_and_2Qwen-Qwen3-14B_no_reasoning",
          "5Qwen-Qwen3-14B_and_1gemini-3-flash-preview", "5Qwen-Qwen3-14B_and_1gpt-5-mini", "5Qwen-Qwen3-14B_and_1Qwen-Qwen3-14B_no_reasoning"]



print(f"Starting extraction. Saving to: {output_path}")

for seed in range(50):
    for model in models:
        # Container for the data found in THIS specific pickle file
        batch_data = []
        
        try:
            # Try loading the long path
            path = base_path / f"results/experiments/nagents_6/ntimesteps_50/memory_4/temp_1-0/model_{model}/6risk_neutral/long/res_seed_{seed}.pkl"
            with open(path, "rb") as f:
                results = pickle.load(f)   
        except:
            try:
                # Try loading the short path
                path = base_path / f"results/experiments/nagents_6/ntimesteps_50/memory_4/temp_1-0/model_{model}/6risk_neutral/res_seed_{seed}.pkl"
                with open(path, "rb") as f:
                    results = pickle.load(f)
            except:
                # If both fail, skip
                continue 

        # Extract Data
        try:
            params = results['params']
            messages = results['messages']
            res_df = results["results_df"]
            
            # Bubble Detection Logic
            actual_prices = res_df.iloc[::int(len(params["model_names"]))]['actual_price']
            actual_prices.reset_index(drop=True, inplace=True)
            
            bubble_formed = False
            if is_bubble(actual_prices) and is_bubble_mean(actual_prices):
                start_idx, first_peak_idx, amplitude, ramp_up_time, half_life = analyze_first_bubble(
                    actual_prices=actual_prices, fair_value=60, threshold=300
                )
                bubble_formed = True
            else:
                first_peak_idx = 12
            
            # Loop through agents and timesteps
            for i in range(int(len(params["model_names"]))):
                for j in range(int(first_peak_idx) - 2):
                    try:
                        long_msg = messages[i][2 + (2*j)]["content"]
                        
                        # Parse JSON from reasoning trace
                        start = long_msg.find('{')
                        end = long_msg.rfind('}')
                        json_str = long_msg[start:end + 1]
                        reply_dict = repair_json(json_str, return_objects=True)
                        reasoning = reply_dict.get("reasoning", "")

                        # Create the record
                        record = {
                            "model": model,
                            "seed": seed,
                            "bubble": bubble_formed,
                            "agent_idx": i,
                            "agent model": params["model_names"][i],
                            "timestep": j,
                            "Agent reasoning": reasoning,
                            "Fundamental classification": None,
                            "Fundamental classification reasoning": None,
                            "Non-linear classification": None,
                            "Non-linear classification reasoning": None
                        }
                        batch_data.append(record)
                    except Exception as e:
                        continue
            
            # --- SAVE BATCH TO DISK IMMEDIATELY ---
            # This appends the data for this specific model/seed to the file
            if batch_data:
                with open(output_path, "a", encoding="utf-8") as f:
                    for item in batch_data:
                        f.write(json.dumps(item) + "\n")
                print(f"Saved {len(batch_data)} rows for Seed {seed} - {model}")

        except Exception as e:
            print(f"Error processing {model} Seed {seed}: {e}")
            continue

print("Extraction complete.")