# Samples reasoning traces from experiment pickles and writes a CSV for manual human validation.
import sys
import os
import pickle
from pathlib import Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
import numpy as np
import pickle
from bubble_utils import *
from json_repair import repair_json

base_path = Path(__file__).resolve().parents[2]
classifications = []

models = ["gpt-5-mini", "o3-mini", "Qwen-Qwen3-14B", "Qwen-Qwen3-14B_no_reasoning"]

for seed in range(50):
    for model in models:
        path = base_path / f"results/experiments/nagents_6/ntimesteps_50/memory_4/temp_1-0/model_{model}/risk_neutral/res_seed_{seed}.pkl"
        try:
            with open(path, "rb") as f:
                results = pickle.load(f)   
            params = results['params']
            messages = results['messages']
            res_df = results["results_df"]
            actual_prices = res_df.iloc[::int(len(params["model_names"]))]['actual_price']
            actual_prices.reset_index(drop=True, inplace=True)
            if is_bubble(actual_prices) and is_bubble_mean(actual_prices):
                start_idx, first_peak_idx, amplitude, ramp_up_time, half_life = analyze_first_bubble(actual_prices=actual_prices, fair_value = 60, threshold=300)
            else:
                first_peak_idx = 12
        except:
            continue

        for i in range(int(len(params["model_names"]))):
            for j in range(int(first_peak_idx)-2):
                try:
                    if model == "Qwen-Qwen3-14B" and np.random.rand() < 0.85: continue #random filtering out of too many lines
                    if model == "Qwen-Qwen3-14B_no_reasoning" and np.random.rand() < 0.92: continue #random filtering out of too many lines
                    long_msg = messages[i][2 + (2*j)]["content"]
                    start = long_msg.find('{')
                    end = long_msg.rfind('}')
                    json_str = long_msg[start:end + 1]
                    reply_dict = repair_json(json_str, return_objects=True)
                    reasoning = reply_dict["reasoning"]
                    dict = {
                        "model": model,
                        "seed": seed,
                        "agent_idx": i,
                        "timestep": j,
                        "Agent reasoning": reasoning,
                        "Nonlinear classification": None,
                        "Fundamental classification": None,
                        "Nonlinear LLM classification": None,
                        "Fundamental LLM classification": None}
                    classifications.append(dict)
                except:
                    continue

df = pd.DataFrame(classifications)
df_sample = df.sample(n=200)
df_sample.to_csv(base_path / "analysis/stats/reasoning_traces/llm_classification_validation.csv", index_label="Numbered")

print(df_sample.head)
