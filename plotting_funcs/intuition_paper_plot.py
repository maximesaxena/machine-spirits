# 2×2 grid comparing price trajectories: humans, rational expectations, LLMs with bubbles, LLMs without.
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import glob
import os
import numpy as np
import pickle
import re
import math
from pathlib import Path

participant_color = "#B8AEA6"

markers = ['o', 's', 'X']
markersize = [8,7,8]

def create_re_prices(constant):
    t = np.arange(1,51)
    data = 60 + (constant * ((1.05)**t))
    series = pd.Series(data, name="re_prices")
    flag = series > 1000
    series[flag] = 60
    return series

def pick_cmap_color(cmap_name, idx, total, lo=0.4, hi=0.95):
    """Pick a nicely spaced color from a colormap."""
    cmap = plt.get_cmap(cmap_name)
    return cmap(np.linspace(lo, hi, total)[idx])

plt.rcParams.update({'font.size': 20})          # Controls default text sizes
plt.rcParams.update({'axes.titlesize': 20})     # Subplot titles
plt.rcParams.update({'axes.labelsize': 20})     # X and Y axis labels
plt.rcParams.update({'xtick.labelsize': 20})    # X-axis tick labels
plt.rcParams.update({'ytick.labelsize': 20})    # Y-axis tick labels
plt.rcParams.update({'legend.fontsize': 20})    # Legend size

model_names = {
    "Qwen/Qwen3-14B": "Qwen3-14B",
    "allenai-Olmo-3-7B-Think": "OLMO-Think",
    "allenai-Olmo-3-7B-Instruct": "OLMO-Instruct",
    "gpt-5-mini": "GPT-5-mini",
    "gemma-3-27b-it": "Gemma",
    "gpt-4.1": "GPT-4.1",
    "o3-mini": "o3-mini",
    "o3": "o3",
    "gemini-2.5-flash":"Gemini-2.5-Flash",
    "gemini-3-flash-preview":"Gemini-3-Flash"
}

setting_1 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "Qwen/Qwen3-14B",
    "context_depth":"long"
}

setting_2 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "o3",
    "context_depth":"short"
}

setting_3 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "allenai-Olmo-3-7B-Think",
    "context_depth":"long"
}


setting_4 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "allenai-Olmo-3-7B-Instruct",
    "context_depth":"short"
}


setting_5 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "gpt-4.1",
    "context_depth":"short"
}

setting_6 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "gemini-3-flash-preview",
    "context_depth":"short"
}

settings_bubbles = [setting_1,setting_2, setting_3]
settings_no_bubbles = [setting_4, setting_5, setting_6]

fig, axes = plt.subplots(2,2, figsize=(18, 12), sharex=True)
for ax in axes.flat:
    ax.set_xlim(0, 50)
for ax in axes.flat[:3]:
    ax.set_ylim(0, 1000)
# participant_color = '#E67E22'#"#FF7F50"  # Coral color for participants
# actual_price_color = '#1E3A8A'#'#0A2463'#"#003366"  # Dark blue for actual price
max_plots_per_setting = 1

base_path = Path(__file__).resolve().parents[1]

#############First we plot the human results ##########################

runs_chosen = [1,3,5]
for i in runs_chosen:
    ax = axes[0,0]
    if runs_chosen.index(i) == 0:
        ax.set_ylabel('Price')
    path = base_path / f"human_data/norobgr{i}.txt"
    col_names = ["Actual price", "Agent 1", "Agent 2", "Agent 3", "Agent 4", "Agent 5", "Agent 6"]
    df = pd.read_csv(path, sep="\t", header=None, names=col_names, usecols=range(len(col_names)))
    actual_prices = df["Actual price"]
    # for j in range(1,7):
    #     agent_data = df[f"Agent {j}"]
    #     ax.plot(agent_data.index + 1, agent_data, label=f'Agent {j}',alpha=0.6, color=participant_color,  linewidth=1.2, linestyle='dashed')
    k = runs_chosen.index(i)
    color = pick_cmap_color('Blues', k, len(runs_chosen))
    ax.set_title(f"Humans", loc='left', fontweight='bold', pad=10)
    ax.plot(actual_prices.index + 1 , actual_prices, color=color, label=f'Run {i}', alpha=1, linewidth=2, marker = markers[k], markersize=markersize[k], markeredgecolor="white")
    ax.axhline(y=60, color='grey', linestyle='dashed', zorder=0)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

########### Second we plot the RE results ##########################

runs_chosen = [0,50,300]
for i in runs_chosen:
    ax = axes[0,1]
    actual_prices = create_re_prices(constant=i)
    ax.set_title(f"Rational expectations", loc='left', fontweight='bold', pad=10)
    k = runs_chosen.index(i)
    color = pick_cmap_color('Greens', k, len(runs_chosen))
    ax.plot(actual_prices.index + 1 , actual_prices,color=color, label=f'Constant={i}', alpha=1, linewidth=2, marker = markers[k], markersize = markersize[k], markeredgecolor="white")
    ax.axhline(y=60, color='grey', linestyle='dashed', zorder=0)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)


############ Then we plot the LLM results ###########################

for i, setting in enumerate(settings_bubbles):
    k = settings_bubbles.index(setting)
    color = pick_cmap_color('Oranges', k, len(runs_chosen))
    ax = axes[1,0]
    nagents = setting["nagents"]
    nsteps = setting["nsteps"]
    mem = setting["mem"]
    temp = setting["temp"]
    risk = setting["risk"]
    prompt = setting["prompt_type"]
    model = setting["model"]
    context_depth = setting["context_depth"]
    if context_depth == "long":
        folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{nsteps}/memory_{mem}/temp_{str(float(temp)).replace('.', '-')}/model_6{model.replace('/', '-').replace('.', '-')}/6{risk}/long"
    else:
        folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{nsteps}/memory_{mem}/temp_{str(float(temp)).replace('.', '-')}/model_6{model.replace('/', '-').replace('.', '-')}/6{risk}"

    ax.set_title("LLMs (bubbles)", loc='left', fontweight='bold', pad=10)
    for j in range(max_plots_per_setting):
        if prompt == "normal":
            file_path = os.path.join(folder_path, f"res_seed_{j}.pkl")
        else:
            file_path = os.path.join(folder_path, f"res_seed_{j}_{prompt}.pkl")
        with open(file_path, 'rb') as f:
            results = pickle.load(f)
        df = results["results_df"]
        actual_price = df.iloc[::6]['actual_price']
        actual_price.reset_index(drop=True, inplace=True)
        if nsteps >50:
            actual_price = actual_price[:50]
        # for agent in range(nagents):
        #     agent_data = df[(df['agent_id'] == agent) & (df["time_step"]<50)]
        #     ax.plot(agent_data['time_step'] + 1, agent_data['predicted_price'], label=f'Agent {agent}',alpha=0.6, color=participant_color,  linewidth=1.2, linestyle='dashed')
        ax.plot(actual_price.index + 1, actual_price, color=color, label=f'{model_names[model]}', alpha=1, linewidth=2, marker = markers[k], markersize=markersize[k], markeredgecolor="white")
        ax.axhline(y=60, color='grey', linestyle='dashed', zorder=0)
        ax.set_xlabel('Time', loc='right')
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.set_ylabel('Price')

############ then we plot the LLM results without bubbles ###########################

for i, setting in enumerate(settings_no_bubbles):
    ax = axes[1,1]
    k = settings_no_bubbles.index(setting)
    color = pick_cmap_color('Purples', k, len(runs_chosen))
    nagents = setting["nagents"]
    nsteps = setting["nsteps"]
    mem = setting["mem"]
    temp = setting["temp"]
    risk = setting["risk"]
    prompt = setting["prompt_type"]
    model = setting["model"]
    context_depth = setting["context_depth"]
    if context_depth == "long":
        folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{nsteps}/memory_{mem}/temp_{str(float(temp)).replace('.', '-')}/model_6{model.replace('/', '-').replace('.', '-')}/6{risk}/long"
    else:
        folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{nsteps}/memory_{mem}/temp_{str(float(temp)).replace('.', '-')}/model_6{model.replace('/', '-').replace('.', '-')}/6{risk}"

    ax.set_title("LLMs (no bubbles)", loc='left', fontweight='bold', pad=10)
    for j in range(max_plots_per_setting):
        if prompt == "normal":
            file_path = os.path.join(folder_path, f"res_seed_{j}.pkl")
        else:
            file_path = os.path.join(folder_path, f"res_seed_{j}_{prompt}.pkl")
        with open(file_path, 'rb') as f:
            results = pickle.load(f)
        df = results["results_df"]
        actual_price = df.iloc[::6]['actual_price']
        actual_price.reset_index(drop=True, inplace=True)
        if nsteps >50:
            actual_price = actual_price[:50]
        # for agent in range(nagents):
        #     agent_data = df[(df['agent_id'] == agent) & (df["time_step"]<50)]
        #     ax.plot(agent_data['time_step'] + 1, agent_data['predicted_price'], label=f'{model_names[model]}',alpha=0.6, color=participant_color,  linewidth=1.2, linestyle='dashed')
        ax.set_ylim(0,150)
        ax.set_yticks([0,50,100,150])
        ax.plot(actual_price.index + 1, actual_price,color=color, label=model_names[model], alpha=1, linewidth=2, marker = markers[k], markersize=markersize[k], markeredgecolor="white")
        ax.axhline(y=60, color='grey', linestyle='dashed', zorder=0)
        ax.set_xlabel('Time', loc='right')
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        note = 'Note: y-axis truncated at 150 for visibility'
        ax.text(
        0.01, 0.95, note,
        transform=ax.transAxes,   # relative to the axis (0–1)
        fontsize=20, color='black', style='italic',
        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.7),
        zorder=5)

for ax in axes.flat[:2]:
    handles, labels = ax.get_legend_handles_labels()
    
    # 2. Deduplicate them
    by_label = {}
    for h, l in zip(handles, labels):
        if l not in by_label and not l.startswith('_'):
            by_label[l] = h
    
    # 3. Add the legend below the subplot
    if by_label:
        ax.legend(
            by_label.values(), 
            by_label.keys(), 
            loc='upper center',          # Anchors the top of the legend...
            bbox_to_anchor=(0.5, 0), # ...to a point slightly below the x-axis
            ncol=3,                      # Spread items across 3 columns
            frameon=False,               # Removes the border lines and background box
            fontsize=20,
            columnspacing=0.8
        )

for ax in axes.flat[2:]:
    handles, labels = ax.get_legend_handles_labels()
    
    # 2. Deduplicate them
    by_label = {}
    for h, l in zip(handles, labels):
        if l not in by_label and not l.startswith('_'):
            by_label[l] = h
    
    # 3. Add the legend below the subplot
    if by_label:
        ax.legend(
            by_label.values(), 
            by_label.keys(), 
            loc='upper center',          # Anchors the top of the legend...
            bbox_to_anchor=(0.5, -0.1), # ...to a point slightly below the x-axis
            ncol=3,                      # Spread items across 3 columns
            frameon=False,               # Removes the border lines and background box
            fontsize=20,
            columnspacing=0.8
        )

plt.subplots_adjust(left=0.12, right=0.95, top=0.92, bottom=0.07, hspace=0.3, wspace=0.2)   
save_path = base_path / "results/plots"
os.makedirs(save_path, exist_ok=True)
plt.savefig(os.path.join(save_path, f'paper_plot_models_intuition.png'), dpi=300, bbox_inches='tight', format='png')
plt.show()