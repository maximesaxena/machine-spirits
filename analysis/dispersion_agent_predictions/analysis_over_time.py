# Computes and plots the proportion of common error relative to total error over simulation timesteps.
import pickle
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import utils
import re
import dataframe_image as dfi

base_path = Path(__file__).resolve().parents[2]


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



#all_settings = [setting_1, setting_2, setting_3, setting_4, setting_5, setting_6, setting_7, setting_8, setting_9, setting_10, setting_11]
#all_settings = [setting_1]
#all_settings = [setting_3, setting_4, setting_5, setting_7, setting_8, setting_9, setting_10, setting_11, setting_12, setting_23, setting_24, setting_25, setting_26, setting_29, setting_30]  
all_settings = [setting_4, setting_8, setting_12, setting_23, setting_26]  #only models with bubbles


master_df = pd.DataFrame(index= range(setting_1["nsteps"]))


for setting in all_settings:
    df_list = []
    nagent = setting["nagents"]
    nstep = setting["nsteps"]
    mem = setting["mem"]
    temp = setting["temp"]
    risk = setting["risk"]
    prompt_type = setting["prompt_type"]
    mod = setting["model"]
    context_depth = setting["Context Depth"]
    mod_str = re.sub(r'\W+', '-', str(mod))
    temp_str = str(float(temp)).replace(".", "-")
    if prompt_type not in ["normal"]:
        prompt_str = f"_{prompt_type}"
    else:
        prompt_str = ""

    for repeat in range(50):
        if context_depth == "long":
            file_path = base_path / f"results/experiments/nagents_{nagent}/ntimesteps_{nstep}/memory_{mem}/temp_{temp_str}/model_{mod_str}/{risk}/long/res_seed_{repeat}{prompt_str}.pkl"
        else:
            file_path = base_path / f"results/experiments/nagents_{nagent}/ntimesteps_{nstep}/memory_{mem}/temp_{temp_str}/model_{mod_str}/{risk}/res_seed_{repeat}{prompt_str}.pkl"
    
        try:
            with open(file_path, "rb") as f:
                data = pickle.load(f)
                results_df = data["results_df"]
                
        

            df = pd.DataFrame(index=range(nstep), columns = ["Proportion Avg common error"])


            for t in range(nstep):
                results_df_t = results_df[results_df["time_step"]==t]
                actual_price = results_df_t["actual_price"].values[0]
                average_prediction = results_df_t["predicted_price"].mean()
                avg_individual_error = ((results_df_t["actual_price"] - results_df_t["predicted_price"])**2).mean()
                avg_common_error = ((average_prediction - actual_price)**2)
                df.loc[t, "Proportion Avg common error"] = avg_common_error / avg_individual_error if avg_individual_error > 0 else np.nan     
            df_list.append(df)
        except:
            continue
    df_concat = pd.concat(df_list, axis=1)
    df_concat["Mean"] = df_concat.mean(axis=1)
    master_df[mod] = df_concat["Mean"]

##################### ADD ON THE HUMAN RESULTS ##################################
holder_df = pd.DataFrame(index = range(50), columns=[f"Repeat {i}" for i in range(1,7)])
for i in range(1,7):
    path = base_path / f"human_data/norobgr{i}.txt"

    col_names = ["Actual price", "Agent 1", "Agent 2", "Agent 3", "Agent 4", "Agent 5", "Agent 6"]
    df = pd.read_csv(path, sep="\t", header=None, names=col_names, usecols=range(len(col_names)))

    for i, row in df.iterrows():
        actual_price = row["Actual price"]
        predictions = row[1:].values
        avg_prediction = predictions.mean()
        avg_individual_error = ((predictions - actual_price)**2).mean()
        avg_common_error = ((avg_prediction - actual_price)**2)
        prop_common_error = avg_common_error / avg_individual_error if avg_individual_error > 0 else np.nan
        holder_df.loc[i, f"Repeat {i}"] = prop_common_error
holder_df["Mean"] = holder_df.mean(axis=1)
master_df["Human"] = holder_df["Mean"]

print(master_df)


import pandas as pd
import matplotlib.pyplot as plt

# Assuming 'master_df' is already loaded in your environment

fig, ax = plt.subplots(figsize=(12, 6))

# List of distinct markers to ensure each column has a separate shape
markers = ['o', 's', '^', 'D', 'v', '*']

# Loop through each column in the dataframe
for i, col in enumerate(master_df.columns):
    ax.plot(
        master_df.index,          # X-axis: timesteps corresponding to the index
        master_df[col],           # Y-axis: values in the current column
        marker=markers[i % len(markers)], # Assign a unique marker shape
        linestyle='-',            # Add a line connecting the markers
        markersize=6,             # Adjust marker size
        label=col                 # Add label for the legend
    )

# Formatting the plot
ax.set_xlabel('Timesteps')
ax.set_ylabel('Scores / Values')
ax.set_title('Model Performance Over Timesteps')

# Move the legend outside the plot so it doesn't overlap with the data lines
ax.legend(title='Models', bbox_to_anchor=(1.05, 1), loc='upper left')

# Add a subtle grid for easier reading
ax.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout() # Ensures everything fits without getting cut off
plt.savefig(base_path / "analysis/dispersion_agent_predictions/performance_over_time.png", dpi=300, bbox_inches='tight')
plt.show()


   
