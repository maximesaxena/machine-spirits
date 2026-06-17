"""
Plan is to use different measures with different parameters to classify each run into bubble or no bubble. Then compare across them 
"""

import pandas as pd
import numpy as np
import pickle
import re
from sklearn.metrics import cohen_kappa_score
import seaborn as sns
import matplotlib.pyplot as plt

########## These are the bubble measures #########################################

def is_bubble(actual_prices: pd.Series, threshold: float = 300, persist_steps: int = 5):
    """
    Returns a simple bool for if there is a bubble in the run as defined
    by prices exceeding threshold for persist_steps consecutive steps.
    
    :param actual_prices: pd series with realised market prices in 
    """
    above_prices = actual_prices > threshold

    is_high = above_prices.any()
    consec = np.convolve(above_prices.astype(int),
                     np.ones(persist_steps, dtype=int),
                     mode="valid")
    is_persistant = (consec >= persist_steps).any()


    return is_high and is_persistant

def is_bubble_mean(actual_prices: pd.Series, fundamental: float = 60, multiple: float = 2):
    """
    Calculate if bubble according to the mean price being twice the fundamental price.
    
    :param actual_prices: pd series with realised market prices in
    :param fundamental: fundamental value
    """
    return actual_prices.mean() >= multiple * fundamental

##################### Next define the settings we want to explore #####################

thresholds = [180, 240, 300, 360, 420]
steps = [3,5,7]
multiples = [1.5,2,2.5,3]

#################### Create a list of dicts with each bubble run and its 18 classifications ###########

base_path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked"



setting_1 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "short"
}

setting_2 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_3 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_4 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Think",
    "repeat": None,
    "Context Depth": "long"
}

setting_5 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemma-3-27b-it",
    "repeat": None,
    "Context Depth": "short"
}

setting_6 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemma-3-12b-it",
    "repeat": None,
    "Context Depth": "short"
}

setting_7 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gpt-5-mini",
    "repeat": None,
    "Context Depth": "short"
}

setting_8 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6o3-mini",
    "repeat": None,
    "Context Depth": "short"
}

setting_9 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen2.5-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_10 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gpt-4.1",
    "repeat": None,
    "Context Depth": "short"
}

setting_11 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gpt-4o-mini",
    "repeat": None,
    "Context Depth": "short"
}

setting_12 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6o3",
    "repeat": None,
    "Context Depth": "short"
}

setting_13 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "maths",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_14 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "explicit",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_15 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "handhold",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_16 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "extrapolate",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_17 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "nonlinear",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_18 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "3Qwen-Qwen3-14B_and_3Qwen-Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "long"
}

setting_19 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "3Qwen-Qwen3-14B_and_3gemma-3-27b-it",
    "repeat": None,
    "Context Depth": "long"
}

setting_20 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen-Qwen3-14B_and_1Qwen-Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "long"
}

setting_21 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "4Qwen-Qwen3-14B_and_2Qwen-Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "long"
}

setting_22 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen/Qwen3-14B_and_1gpt-5-mini",
    "repeat": None,
    "Context Depth": "long"
}

setting_23 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_24 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "repeat": None,
    "Context Depth": "long"
}

setting_25 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_26 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-32B",
    "repeat": None,
    "Context Depth": "long"
}

setting_27 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "3Qwen/Qwen3-14B_and_3gpt-5-mini",
    "repeat": None,
    "Context Depth": "long"
}

setting_28 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "1Qwen-Qwen3-14B_and_1allenai-Olmo-3-7B-Think_and_1gemma-3-27b-it_and_1gpt-4o-mini_and_1gpt-5-mini_and_1o3-mini",
    "repeat": None,
    "Context Depth": "long"
}

setting_29 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_30 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-2.5-flash",
    "repeat": None,
    "Context Depth": "short"
}

setting_31 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "long"
}


repeats = [x for x in range(50)]

all_settings = [setting_3, setting_4, setting_5, setting_7, setting_8, setting_9, setting_10, setting_11, setting_12, setting_23, setting_24, setting_25, setting_26, setting_29, setting_30] #homogeneous markets


run_list = [{**s, "repeat": r} for s in all_settings for r in repeats]
metric_run_list = []

for run in run_list:
    nagent = run["nagents"]
    nstep = run["nsteps"]
    mem = run["mem"]
    temp = run["temp"]
    risk = run["risk"]
    prompt_type = run["prompt_type"]
    mod = run["model"]
    repeat = run["repeat"]
    mod_str = re.sub(r'\W+', '-', str(mod))
    temp_str = str(float(temp)).replace(".", "-")
    context_depth = run["Context Depth"]
    if prompt_type not in ["normal"]:
        prompt_str = f"_{prompt_type}"
    else:
        prompt_str = ""

    if context_depth == "long":
        file_path = base_path + fr"\results\experiments\nagents_{nagent}\ntimesteps_{nstep}\memory_{mem}\temp_{temp_str}\model_{mod_str}\{risk}\long\res_seed_{repeat}{prompt_str}.pkl"
    else:
        file_path = base_path + fr"\results\experiments\nagents_{nagent}\ntimesteps_{nstep}\memory_{mem}\temp_{temp_str}\model_{mod_str}\{risk}\res_seed_{repeat}{prompt_str}.pkl"
    model_ran = 1
    try:
        with open(file_path, "rb") as f:
            results = pickle.load(f)
        res_df = results["results_df"]
        actual_prices = res_df.iloc[::int(nagent)]['actual_price']
        actual_prices.reset_index(drop=True, inplace=True)
    except:
        continue
    
    metrics = {
        "Model": mod,
        "Temp": temp,
        "Mem": mem,
        "Risk": risk,
        "Steps": nstep,
        "NAgents": nagent,
        "Prompt": prompt_type,
        "Repeat": repeat}

    for threshold in thresholds:
        for step in steps:
            metrics[f"Paper ({threshold},{step})"] = int(is_bubble(actual_prices,threshold, step))
    
    for mult in multiples:
        metrics[f"Mean ({mult})"] = int(is_bubble_mean(actual_prices, 60, mult))
    
    metric_run_list.append(metrics)

df = pd.DataFrame(metric_run_list)

print(df["Paper (300,3)"].mean())
print(len(df))

 ##################### Next we do some anaylsis to see how similar they are #############################

long_columns = df.columns
columns = [col for col in long_columns if col not in ["Model", "Temp", "Mem", "Risk", "Steps", "NAgents", "Prompt", "Repeat"]]
kappa_matrix = pd.DataFrame(index=columns, columns=columns)

for row in columns:
    for col in columns:
        kappa_matrix.loc[row,col] = cohen_kappa_score(df[row], df[col]) 

print(kappa_matrix.min().min())


plt.figure(figsize=(16, 14))
sns.heatmap(
    kappa_matrix.astype(float), 
    annot=True,          # Show the numerical values in cells
    cmap='RdBu_r',       # Red for disagreement, Blue for agreement
    center=0,            # 0 is the neutral point (random chance)
    vmin=-1, vmax=1,     # Range of Kappa
    fmt=".2f",           # Round to 2 decimal places
    linewidths=0.5,
    annot_kws={"size": 14}
)
plt.xticks(rotation=45, ha='right', fontsize=16)
plt.yticks(fontsize=16)
plt.tight_layout()
#plt.savefig(r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\figures\robust_kappa.png", dpi=300)
plt.show()