# Price trajectory plot for selected mixed-market seeds illustrating the variety of emergent outcomes.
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
from matplotlib.lines import Line2D

participant_color = "#B8AEA6"
colour1 = "#1E3A8A"  # Dark blue
colour2 = "#E67E22"  # Coral    
colour3 = "#2E8B57"  # Sea green
colour4 = "#8B0000"  # Dark red
colour5 = "#A1B81E"  # Dark red

colours = [colour1, colour2, colour3, colour4, colour5]
markers = ['o', 's', 'D', '^', 'P']  # Circle, square, diamond, triangle


plt.rcParams.update({'font.size': 18})          # Controls default text sizes
plt.rcParams.update({'axes.titlesize': 18})     # Subplot titles
plt.rcParams.update({'axes.labelsize': 18})     # X and Y axis labels
plt.rcParams.update({'xtick.labelsize': 18})    # X-axis tick labels
plt.rcParams.update({'ytick.labelsize': 18})    # Y-axis tick labels
plt.rcParams.update({'legend.fontsize': 18})    # Legend size

model_names = {
    "Qwen/Qwen3-14B": "Qwen3-14B",
    "allenai-Olmo-3-7B-Think": "OLMO-Think",
    "allenai-Olmo-3-7B-Instruct": "OLMO-Instruct",
    "gpt-5-mini": "GPT-5-mini",
    "gemma-3-27b-it": "Gemma",
    "gpt-4.1": "GPT-4.1",
    "o3-mini": "o3-mini",
    "o3": "o3",
    "gemini-2.5-flash":"Gemini 2.5 Flash",
    "gemini-3-flash-preview":"Gemini 3 Flash",
    "6Qwen/Qwen3-14B": "Qwen3",
    "5Qwen/Qwen3-14B_and_1gpt-5-mini": "Qwen3 vs GPT-5-mini",
    "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview": "Qwen3 vs Gemini 3 Flash"
}

setting = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "1Qwen-Qwen3-14B_and_1allenai-Olmo-3-7B-Think_and_1deepseek-ai-DeepSeek-R1-Distill-Llama-8B_and_1gemini-3-flash-preview_and_1gemma-3-27b-it_and_1gpt-5-mini",
    "context_depth":"long",
}


base_path = Path(__file__).resolve().parents[1]



############ Then we plot the LLM results ###########################
seed_list = [0, 19, 11, 6, 40]

for i in seed_list:
    k = seed_list.index(i)
    color = colours[k]
    nagents = setting["nagents"]
    nsteps = setting["nsteps"]
    mem = setting["mem"]
    temp = setting["temp"]
    risk = setting["risk"]
    prompt = setting["prompt_type"]
    model = setting["model"]
    context_depth = setting["context_depth"]
    seed = i
    if context_depth == "long":
        folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{nsteps}/memory_{mem}/temp_{str(float(temp)).replace('.', '-')}/model_{model.replace('/', '-').replace('.', '-')}/6{risk}/long"
    else:
        folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{nsteps}/memory_{mem}/temp_{str(float(temp)).replace('.', '-')}/model_{model.replace('/', '-').replace('.', '-')}/6{risk}"

    if prompt == "normal":
        file_path = os.path.join(folder_path, f"res_seed_{seed}.pkl")
    else:
        file_path = os.path.join(folder_path, f"res_seed_{seed}_{prompt}.pkl")
    with open(file_path, 'rb') as f:
        results = pickle.load(f)
    df = results["results_df"]
    actual_price = df.iloc[::6]['actual_price']
    actual_price.reset_index(drop=True, inplace=True)
    if nsteps >50:
        actual_price = actual_price[:50]
    plt.plot(actual_price.index + 1, actual_price, color=color, label=i, alpha=1, linewidth=1, marker = markers[k], markersize=5, markeredgecolor='white', markeredgewidth=0.5)

plt.xlabel('Time', loc='center')
plt.ylabel('Price')
plt.hlines(y=60,xmin=0, xmax=50 , color='grey', linestyle='dashed', zorder=0)
plt.xlim(0, 50)
plt.ylim(0, 1000)

plt.tight_layout()
ax = plt.gca()  # or use your specific ax
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)

legend_elements = [
    Line2D([0], [0], marker=markers[0], color='w', label='Single bubble',           markerfacecolor=colours[0], markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker=markers[1], color='w', label='Multiple bubbles',           markerfacecolor=colours[1], markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker=markers[2], color='w', label='Rational ($f_p$)',             markerfacecolor=colours[2], markersize=10, markeredgecolor='black', markeredgewidth=0),
    
    Line2D([0], [0], marker=markers[3], color='w', label='Slow oscillating growth',             markerfacecolor=colours[3], markersize=10, markeredgecolor='black', markeredgewidth=0),
    
    Line2D([0], [0], marker=markers[4], color='w', label='Oscillation near $f_{p}$',             markerfacecolor=colours[4], markersize=10, markeredgecolor='black', markeredgewidth=0),
]

# Add the legend to the plot
ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9, bbox_to_anchor=(0, 1.12), ncol=2)

plt.subplots_adjust(bottom=0.2)
save_path = base_path / "results/plots"
os.makedirs(save_path, exist_ok=True)
plt.savefig(os.path.join(save_path, f'paper_plot_mixed_unpredictable.png'), dpi=300, bbox_inches='tight', format='png')
plt.show()