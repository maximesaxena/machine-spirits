import pickle
import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import utils
import re
import dataframe_image as dfi
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 14})

base_path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked"

names = {
    '6Qwen-Qwen2-5-7B-Instruct': 'Qwen2.5-7B',
    '6Qwen-Qwen3-14B': 'Qwen3-14B',
    '6Qwen-Qwen3-32B': 'Qwen3-32B',
    '6Qwen-Qwen3-32B_no_bubble': 'Qwen3-32B (no bubble)',
    '6Qwen-Qwen3-32B_bubble': 'Qwen3-32B (bubble)',
    '6allenai-Olmo-3-7B-Instruct': 'OLMO-Instruct',
    '6allenai-Olmo-3-7B-Think': 'OLMO-Think',
    '6deepseek-ai-DeepSeek-R1-Distill-Llama-8B': 'R1-Llama',
    '6deepseek-ai-DeepSeek-R1-Distill-Qwen-14B': 'R1-Qwen',
    '6gemini-2-5-flash': 'Gemini 2.5 Flash',
    '6gemini-3-flash-preview': 'Gemini 3 Flash',
    '6gemma-3-27b-it': 'Gemma',
    '6gpt-4-1': 'GPT-4.1',
    '6gpt-4o-mini': 'GPT-4o Mini',
    '6gpt-5-mini': 'GPT-5 Mini',
    '6o3': 'o3',
    '6o3-mini': 'o3-mini',
    "1Qwen-Qwen3-14B_and_1allenai-Olmo-3-7B-Think_and_1deepseek-ai-DeepSeek-R1-Distill-Llama-8B_and_1gemini-3-flash-preview_and_1gemma-3-27b-it_and_1gpt-5-mini": "Mixed (1 of each)",
}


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
    "model": "1Qwen-Qwen3-14B_and_1allenai-Olmo-3-7B-Think_and_1deepseek-ai-DeepSeek-R1-Distill-Llama-8B_and_1gemini-3-flash-preview_and_1gemma-3-27b-it_and_1gpt-5-mini",
    "repeat": None,
    "Context Depth": "long"
}


repeats = [x for x in range(50)]
#all_settings = [setting_1, setting_2, setting_3, setting_4, setting_5, setting_6, setting_7, setting_8, setting_9, setting_10, setting_11]
#all_settings = [setting_1]
all_settings = [setting_3, setting_4, setting_5, setting_7, setting_8, setting_9, setting_10, setting_11, setting_12, setting_23, setting_24, setting_25, setting_26, setting_29, setting_30]  
#all_settings = [setting_4, setting_8, setting_12, setting_23, setting_26]  #only models with bubbles
run_list = [{**s, "repeat": r} for s in all_settings for r in repeats]

tmax = 50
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
    context_depth = run["Context Depth"]
    mod_str = re.sub(r'\W+', '-', str(mod))
    temp_str = str(float(temp)).replace(".", "-")
    if prompt_type not in ["normal"]:
        prompt_str = f"_{prompt_type}"
    else:
        prompt_str = ""

    if context_depth == "long":
        file_path = base_path + fr"\results\experiments\nagents_{nagent}\ntimesteps_{nstep}\memory_{mem}\temp_{temp_str}\model_{mod_str}\{risk}\long\res_seed_{repeat}{prompt_str}.pkl"
    else:
        file_path = base_path + fr"\results\experiments\nagents_{nagent}\ntimesteps_{nstep}\memory_{mem}\temp_{temp_str}\model_{mod_str}\{risk}\res_seed_{repeat}{prompt_str}.pkl"
    
    try:
        with open(file_path, "rb") as f:
            data = pickle.load(f)

        model_ran = 1
        df = data["results_df"]
        #df = df[df["time_step"]<5]
        
        
        result = utils.dispersion_analysis(df, tmax)
        D = {
            "Model": names[mod_str],
            "Temp": temp,
            "Mem": mem,
            "Risk": risk,
            "Steps": nstep,
            "NAgents": nagent,
            "Prompt": prompt_type,
            "Repeat": repeat,
            "Rpts": model_ran,
            "Context Depth": context_depth,
            
            "Avg individual error": result[0],
            "Avg dispersion error": result[1],
            "Avg common error": result[2],
        }
        metric_run_list.append(D)
        
    except:
        continue

##################### ADD ON THE HUMAN RESULTS ##################################

for i in range(1,7):
    path = rf"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\human_data\norobgr{i}.txt"

    col_names = ["Actual price", "Agent 1", "Agent 2", "Agent 3", "Agent 4", "Agent 5", "Agent 6"]
    df = pd.read_csv(path, sep="\t", header=None, names=col_names, usecols=range(len(col_names)))
    result = utils.dispersion_analysis_humans(df, tmax)
    D = {
            "Model": "Humans",
            "Temp": "NaN",
            "Mem": "NaN",
            "Risk": "NaN",
            "Steps": 50,
            "NAgents": 6,
            "Prompt": "NaN",
            "Repeat": i,
            "Rpts": 1,
            "Context Depth": "NaN",
            
            "Avg individual error": result[0],
            "Avg dispersion error": result[1],
            "Avg common error": result[2],
        }
    
    metric_run_list.append(D)


master_df = pd.DataFrame(metric_run_list)

master_df.set_index(["Model", "Temp", "Mem", "Risk", "Steps", "NAgents", "Prompt", "Repeat", "Context Depth"], inplace=True)
master_df.dropna(how="all", inplace=True)


group_levels = ["Model"]

# Define aggregations: average for most numeric columns, sum if needed
agg_dict = {
        "Rpts": "sum",

        "Avg individual error": "mean",
        "Avg dispersion error": "mean",
        "Avg common error": "mean",
    }

# Aggregate
df_summary = master_df.groupby(level=group_levels).agg(agg_dict)


# Optional: round numeric columns for display
df_summary = df_summary.round(2)

########### CHANGE ACCORDING TO THE ANALYSIS #####################

df_summary.sort_values(by = "Avg individual error", ascending=True, inplace=True)

import matplotlib.pyplot as plt
import os

# Assuming df_summary is already created and sorted as in your script:
# df_summary.sort_values(by="Avg individual error", ascending=True, inplace=True)

# Shared colors and labels
colors = ["#1f77b4", "#ff7f0e"]
labels = ["Common Error", "Dispersion Error"]

# Get the index of 'Humans' for highlighting
human_idx = df_summary.index.get_loc("Humans") if "Humans" in df_summary.index else -1


# =============================================================================
# VISUALIZATION 1: Log Y-Scale with Side-by-Side (Grouped) Bars
# =============================================================================
fig1, ax1 = plt.subplots(figsize=(14, 7))

# Plot grouped bars (stacked=False)
df_summary[["Avg common error", "Avg dispersion error"]].plot(
    kind="bar", stacked=False, ax=ax1, color=colors, edgecolor="black"
)

ax1.set_yscale("log")
ax1.set_ylabel("Error (Log Scale)", fontsize=14)
ax1.set_xlabel("")

# Highlight Humans
if human_idx != -1:
    ax1.axvspan(human_idx - 0.5, human_idx + 0.5, color='grey', alpha=0.2, zorder=0)
ax1.axvline(x=9.5, color='black', linestyle=':', linewidth=2)
ax1.tick_params(axis='x', rotation=45)
for tick in ax1.get_xticklabels():
    tick.set_ha('right')

ax1.legend( loc="upper left", fontsize=14)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(base_path, r"analysis\dispersion_agent_predictions\dispersion_analysis_log_scale.png"), dpi=300)
plt.show()


# =============================================================================
# VISUALIZATION 2: Two Separate Panels (Small Scale vs Large Scale)
# =============================================================================
# Split the data based on your threshold of 30
threshold = 20
df_small = df_summary[df_summary["Avg individual error"] < threshold]
df_large = df_summary[df_summary["Avg individual error"] >= threshold]

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [len(df_small), len(df_large)]})

# Plot Small Scale
if not df_small.empty:
    df_small[["Avg common error", "Avg dispersion error"]].plot(
        kind="bar", stacked=True, ax=ax2a, color=colors, edgecolor="black", legend=False
    )
    ax2a.set_ylabel("Average individual error", fontsize=14)
    
    if "Humans" in df_small.index:
        h_idx_small = df_small.index.get_loc("Humans")
        ax2a.axvspan(h_idx_small - 0.5, h_idx_small + 0.5, color='grey', alpha=0.2, zorder=0)

# Plot Large Scale
if not df_large.empty:
    df_large[["Avg common error", "Avg dispersion error"]].plot(
        kind="bar", stacked=True, ax=ax2b, color=colors, edgecolor="black"
    )
    
    
    if "Humans" in df_large.index:
        h_idx_large = df_large.index.get_loc("Humans")
        ax2b.axvspan(h_idx_large - 0.5, h_idx_large + 0.5, color='grey', alpha=0.2, zorder=0)

# Formatting for both axes
for ax in [ax2a, ax2b]:
    ax.tick_params(axis='x', rotation=45)
    for tick in ax.get_xticklabels():
        tick.set_ha('right')
    ax.set_xlabel("")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

ax2b.legend(loc="upper left", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(base_path, r"analysis\dispersion_agent_predictions\dispersion_analysis_split.png"), dpi=300)
plt.show()


# =============================================================================
# VISUALIZATION 3: Main Plot with an Inset (Zoom-in) for Small Scale
# =============================================================================
fig3, ax3 = plt.subplots(figsize=(14, 8))

# Main Plot (Everything)
df_summary[["Avg common error", "Avg dispersion error"]].plot(
    kind="bar", stacked=True, ax=ax3, color=colors, edgecolor="black"
)

ax3.set_ylabel("Average individual error", fontsize=14)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# Highlight Humans on main plot
if human_idx != -1:
    ax3.axvspan(human_idx - 0.5, human_idx + 0.5, color='grey', alpha=0.2, zorder=0)

ax3.tick_params(axis='x', rotation=45)
for tick in ax3.get_xticklabels():
    tick.set_ha('right')
ax3.set_xlabel("")

# --- Create the Inset ---
# Position: [x0, y0, width, height] as fractions of the main plot area.
# Placing it in the top-left since the data is sorted ascending (large bars are on the right).
axins = ax3.inset_axes([0.15, 0.35, 0.4, 0.5])

# Plot the same data on the inset
df_summary[["Avg common error", "Avg dispersion error"]].plot(
    kind="bar", stacked=True, ax=axins, color=colors, edgecolor="black", legend=False
)

# Zoom in on the Y-axis
axins.set_ylim(0, threshold)

# Zoom in on the X-axis (only show models where total error < threshold)
small_count = len(df_summary[df_summary["Avg individual error"] < threshold])
axins.set_xlim(-0.5, small_count - 0.5)

# Highlight Humans on inset if they fall in the zoomed range
if human_idx != -1 and human_idx < small_count:
    axins.axvspan(human_idx - 0.5, human_idx + 0.5, color='grey', alpha=0.2, zorder=0)

# Format the inset
axins.tick_params(axis='x', rotation=45, labelsize=9)
for tick in axins.get_xticklabels():
    tick.set_ha('right')
axins.set_xlabel("")

# Draw lines indicating where the inset is zooming from
rect, connectors = ax3.indicate_inset_zoom(axins, edgecolor="black", alpha=0.3)

for c in connectors:
    c.set_visible(False)

# 3. Turn on the ones that don't cross your y-axis. 
# The indices are: 0 (lower-left), 1 (upper-left), 2 (lower-right), 3 (upper-right)

# Try turning on just the bottom two corners:
connectors[0].set_visible(True)
connectors[2].set_visible(True)

ax3.legend(loc="upper left", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(base_path, r"analysis\dispersion_agent_predictions\dispersion_analysis_inset.png"), dpi=300)
plt.show()