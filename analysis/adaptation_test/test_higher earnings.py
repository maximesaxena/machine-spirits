# Tests whether Gemini/GPT agents earn more than Qwen agents in mixed markets using Mann–Whitney U.
import pandas as pd
import numpy as np
import pickle
import glob
import os
import re

names = {
    'Qwen-Qwen2-5-7B-Instruct': 'Qwen2.5-7B',
    'Qwen-Qwen3-14B': 'Qwen3-14B',
    'Qwen-Qwen3-14B_no_reasoning': 'Qwen3-14B NR',
    'Qwen-Qwen3-32B': 'Qwen3-32B',
    'Qwen-Qwen3-32B_no_bubble': 'Qwen3-32B (no bubble)',
    'Qwen-Qwen3-32B_bubble': 'Qwen3-32B (bubble)',
    'allenai-Olmo-3-7B-Instruct': 'OLMO-Instruct',
    'allenai-Olmo-3-7B-Think': 'OLMO-Think',
    'deepseek-ai-DeepSeek-R1-Distill-Llama-8B': 'R1 (Llama 8B)',
    'deepseek-ai-DeepSeek-R1-Distill-Qwen-14B': 'R1 (Qwen 14B)',
    'gemini-2-5-flash': 'Gemini 2.5 Flash',
    'gemini-3-flash-preview': 'Gemini 3 Flash',
    'gemma-3-27b-it': 'Gemma',
    'gpt-4-1': 'GPT-4.1',
    'gpt-4o-mini': 'GPT-4o Mini',
    'gpt-5-mini': 'GPT-5 Mini',
    'o3': 'o3',
    'o3-mini': 'o3-mini'
}


setting_3 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview",
    "context_depth":"long",
}


setting_5 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen-Qwen3-14B_and_1gpt-5-mini",
    "context_depth":"long",
}


settings = [setting_3, setting_5]


nagents = 6
ntimesteps = 50
memory = 4
temperature = 1
risk = "6risk_neutral"  #"risk_averse"  #"risk_seeking" "3risk_neutral3risk_seeking"
reply = "normal"
base_path = Path(__file__).resolve().parents[2]

results_list = []

for setting in settings:
    model = setting["model"]
    folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{ntimesteps}/memory_{memory}/temp_{str(float(temperature)).replace('.', '-')}/model_{model.replace('/', '-').replace('.', '-')}/{risk}/long"

    if reply == "normal":
        wide_file_list = glob.glob(os.path.join(folder_path, "res_seed_*.pkl")) 
        pattern = re.compile(r"\d\.pkl$")
        file_list = [f for f in wide_file_list if pattern.search(f)] 
    else:  
        file_list = glob.glob(os.path.join(folder_path, f"res_seed_*_{reply}.pkl"))


    if not file_list:
        raise ValueError("Please check you have run these experiments")


    for file in file_list:
        match = re.search(r'(\d+)\.pkl$', file)
        seed = int(match.group(1)) if match else None
        with open(file, "rb") as f:
            results = pickle.load(f)
        df_results = results["results_df"]
        model_list = results["params"]["model_names"]
        for agent_model in set(model_list):
            indices = [i for i, val in enumerate(model_list) if val == agent_model]
            for i in indices:
                df = df_results[df_results["agent_id"] == i]
                earnings = df["reward"]     
                D = {
                    "model": model,
                    "seed": seed,
                    "agent_model": agent_model,
                    "agent_id": i,
                    "earnings": earnings.tolist()
                }  
                results_list.append(D)

gemini_earnings_list = []
gpt5_earnings_list = []
for res in results_list:
    if res["agent_model"] == "gemini-3-flash-preview":
        gemini_earnings_list.extend(res["earnings"])
    elif res["agent_model"] ==  "gpt-5-mini":
        gpt5_earnings_list.extend(res["earnings"])


from scipy import stats


print("\n--- Statistical Test: Gemini vs GPT-5 Earnings ---")

# 2. Mann-Whitney U test (non-parametric, doesn't assume normality)
# alternative='greater' tests if distribution of gemini > gpt5
u_stat, p_val_u = stats.mannwhitneyu(gemini_earnings_list, gpt5_earnings_list, alternative='greater')
print(f"\nMann-Whitney U test:")
print(f"  U-statistic: {u_stat:.4f}")
print(f"  p-value:     {p_val_u:.4e}")

# Quick significance check (alpha = 0.05)
if p_val_u < 0.001:
    print("\nResult: Gemini earnings are statistically significantly LARGER than GPT-5 (p < 0.001).")
else:
    print("\nResult: Not enough evidence to say Gemini earnings are significantly larger than GPT-5 (p >= 0.001).")
print("---------------------------------------------------\n")