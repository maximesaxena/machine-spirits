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

base_path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked"

names = {
    '6Qwen-Qwen2-5-7B-Instruct': 'Qwen2.5-7B',
    '6Qwen-Qwen3-14B': 'Qwen3-14B',
    '6Qwen-Qwen3-32B': 'Qwen3-32B',
    '6Qwen-Qwen3-32B_no_bubble': 'Qwen3-32B (no bubble)',
    '6Qwen-Qwen3-32B_bubble': 'Qwen3-32B (bubble)',
    '6allenai-Olmo-3-7B-Instruct': 'OLMO-Instruct',
    '6allenai-Olmo-3-7B-Think': 'OLMO-Think',
    '6deepseek-ai-DeepSeek-R1-Distill-Llama-8B': 'R1 (Llama 8B)',
    '6deepseek-ai-DeepSeek-R1-Distill-Qwen-14B': 'R1 (Qwen 14B)',
    '6gemini-2-5-flash': 'Gemini 2.5 Flash',
    '6gemini-3-flash-preview': 'Gemini 3 Flash',
    '6gemma-3-27b-it': 'Gemma',
    '6gpt-4-1': 'GPT-4.1',
    '6gpt-4o-mini': 'GPT-4o Mini',
    '6gpt-5-mini': 'GPT-5 Mini',
    '6o3': 'o3',
    '6o3-mini': 'o3-mini'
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

# --- DEFINE YOUR Y-AXIS BREAK POINTS ---
# Look at your data and set where you want the y-axis to skip
# For example, if your low group ends around 5, and high group starts at 50:
Y_MAX_LOWER = 30   # The top of the bottom plot
Y_MIN_UPPER = 3000  # The bottom of the top plot

# 2. Create a figure with two subplots stacked vertically
fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, 
                                        gridspec_kw={'height_ratios': [9, 1]})
fig.subplots_adjust(hspace=0.03)  # Bring the plots close together

# 3. Plot the exact same data on BOTH axes
df_summary[["Avg common error", "Avg dispersion error"]].plot(
    kind="bar", stacked=True, ax=ax_top, color=["#1f77b4", "#ff7f0e"], edgecolor="black", legend=False
)
df_summary[["Avg common error", "Avg dispersion error"]].plot(
    kind="bar", stacked=True, ax=ax_bottom, color=["#1f77b4", "#ff7f0e"], edgecolor="black", legend=False
)

# 4. Zoom in on the respective y-axis ranges
ax_top.set_ylim(Y_MIN_UPPER, df_summary["Avg individual error"].max() * 1.1)  # Top chart limits
ax_bottom.set_ylim(0, Y_MAX_LOWER)                   
ax_top.tick_params(axis='y', pad=10)
ax_bottom.tick_params(axis='y', pad=10)

# 5. Hide the borders between the subplots
ax_top.spines['bottom'].set_visible(False)
ax_top.spines['top'].set_visible(False)
ax_top.spines['right'].set_visible(False)
ax_bottom.spines['top'].set_visible(False)
ax_bottom.spines['right'].set_visible(False)

# Remove the x-axis ticks on the top plot so they don't look messy
ax_top.tick_params(
axis='x', # apply to both x and y axes
which='both', # affect both major and minor ticks
bottom=False, # hide ticks at bottom
top=False, # hide ticks at top
labelbottom=False,# hide x-axis labels
)

ax_bottom.set_xlabel("")

# 6. Draw the squiggles (diagonal cut lines)
d = .01  # Size of the diagonal lines in axes coordinates

# Arguments to pass to plot
kwargs = dict(transform=ax_top.transAxes, color='black', clip_on=False)
ax_top.plot((-d, +d), (-d, +d), **kwargs)        # Top-left diagonal
#ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)  # Top-right diagonal

kwargs.update(transform=ax_bottom.transAxes)  # Switch to the bottom axes
ax_bottom.plot((-d, +d), (1 - d, 1 + d), **kwargs)  # Bottom-left diagonal
#ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)  # Bottom-right diagonal

human_idx = df_summary.index.get_loc("Humans")
# Draw a gentle background span on both axes.
# zorder=0 keeps it behind the bars, alpha makes it transparent.
ax_top.axvspan(human_idx - 0.5, human_idx + 0.5, color='grey', alpha=0.2, zorder=0)
ax_bottom.axvspan(human_idx - 0.5, human_idx + 0.5, color='grey', alpha=0.2, zorder=0)
# Center a common y-label across both subplots
fig.text(0.04, 0.5, 'Average individual error', va='center', rotation='vertical', fontsize=14)


ax_bottom.tick_params(axis='x', rotation=45)
for tick in ax_bottom.get_xticklabels():
    tick.set_ha('right')

handles, default_labels = ax_top.get_legend_handles_labels()

# 2. Recreate the legend using those handles alongside your custom labels
ax_top.legend(handles=handles, 
              labels=["Common Error", "Dispersion Error"],  
              loc="upper left", 
              fontsize=14,          
              title_fontsize=16)

plt.tight_layout(rect=[0.05, 0, 1, 1]) # Adjust layout to make room for the shared Y-label
out_path = os.path.join(base_path, r"analysis\dispersion_agent_predictions\dispersion_analysis_bar_plot.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight', format='png')
plt.show()
