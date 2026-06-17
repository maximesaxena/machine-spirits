# Price trajectories with embedded agent reasoning quotes illustrating cross-model adaptation.
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as patches
import glob
import os
import numpy as np
import pickle
import re
import math
from pathlib import Path
from matplotlib.lines import Line2D
import textwrap

participant_color = "#B8AEA6"
colour1 = "#8B0000"  # Dark blue / Redish based on hex
colour2 = "#E67E22"  # Coral    
colour3 = "#1E3A8A"  # Sea green / Blue based on hex

colours = [colour1, colour2, colour3]
markers = ['o', 's', 'D']  # Circle, square, diamond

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
    "6Qwen/Qwen3-14B": "Qwen3-14B",
    "5Qwen/Qwen3-14B_and_1gpt-5-mini": "Qwen3-14B vs GPT-5-mini",
    "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview": "Qwen3-14B vs Gemini 3 Flash"
}

setting_2 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "context_depth":"long",
    "seed": 0
}

setting_3 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen/Qwen3-14B_and_1gpt-5-mini",
    "context_depth":"long",
    "seed": 0
}

setting_1 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview",
    "context_depth":"long",
    "seed": 2
}

settings = [setting_1, setting_2, setting_3]
base_path = Path(__file__).resolve().parents[1]

# Increased figure size for more vertical text room
fig, ax = plt.subplots(figsize=(15, 7)) 

############ Then we plot the LLM results ###########################

for i, setting in enumerate(settings):
    k = settings.index(setting)
    color = colours[k]
    nagents = setting["nagents"]
    nsteps = setting["nsteps"]
    mem = setting["mem"]
    temp = setting["temp"]
    risk = setting["risk"]
    prompt = setting["prompt_type"]
    model = setting["model"]
    context_depth = setting["context_depth"]
    seed = setting["seed"]
    
    if context_depth == "long":
        folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{nsteps}/memory_{mem}/temp_{str(float(temp)).replace('.', '-')}/model_{model.replace('/', '-').replace('.', '-')}/6{risk}/long"
    else:
        folder_path = base_path / f"results/experiments/nagents_{nagents}/ntimesteps_{nsteps}/memory_{mem}/temp_{str(float(temp)).replace('.', '-')}/model_{model.replace('/', '-').replace('.', '-')}/6{risk}"

    if prompt == "normal":
        file_path = os.path.join(folder_path, f"res_seed_{seed}.pkl")
    else:
        file_path = os.path.join(folder_path, f"res_seed_{seed}_{prompt}.pkl")
        
    try:
        with open(file_path, 'rb') as f:
            results = pickle.load(f)
        df = results["results_df"]
        actual_price = df.iloc[::6]['actual_price']
        actual_price.reset_index(drop=True, inplace=True)
        if nsteps > 50:
            actual_price = actual_price[:50]
            
        ax.plot(actual_price.index + 1, actual_price, color=color, label=model_names[model], alpha=1, linewidth=2, marker=markers[k], markersize=5, markeredgecolor='white', markeredgewidth=0.5)
    except FileNotFoundError:
        print(f"Warning: Could not find file {file_path}")

# --- NEW: Fixed Dimension Bounding Boxes (Guarantees Equal Widths) ---

# 1. Define the 4 quotes
gemini_q1 = '"...participants have transitioned from conservative estimation to aggressive trend-following"'
gemini_q2 = '"Analysis... suggests that the market participants are using a trend-following heuristic..."'

gpt_q1 = '"...I blend the trend projection (weight 0.6) and the fundamental (weight 0.4)..."'
gpt_q2 = '"...average them to balance linear acceleration and multiplicative growth."'

# 2. Wrap text to fit inside the physical dimensions of the box
wrap_width = 38 
g_text1 = textwrap.fill(gemini_q1, width=wrap_width)
g_text2 = textwrap.fill(gemini_q2, width=wrap_width)
gpt_text1 = textwrap.fill(gpt_q1, width=wrap_width)
gpt_text2 = textwrap.fill(gpt_q2, width=wrap_width)

# 3. Setup Explicit Box Dimensions (Relative to figure size 0-1)
box_width = 0.32
box_height = 0.11
x_pos = 0.04

# 4. Define Equal Spacing Y-Coordinates
y_gemini_h = 0.93
y_g_box1 = 0.74    # Bottom left corner of Gemini Box 1
y_g_box2 = 0.58    # Bottom left corner of Gemini Box 2

y_gpt_h = 0.5
y_gpt_box1 = 0.31  # Bottom left corner of GPT Box 1
y_gpt_box2 = 0.15  # Bottom left corner of GPT Box 2

def add_quote_box(fig, x, y, w, h, text, color):
    # Draw the exact, fixed-size background rectangle
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02",
        fc="#F8F9FA", ec=color, lw=2,
        transform=fig.transFigure, clip_on=False
    )
    fig.patches.append(rect)
    # Overlay the text exactly in the vertical center of the rectangle
    fig.text(x + 0.015, y + (h / 2), text, fontsize=18, va='center', ha='left', color='black')

# Add Headings
fig.text(x_pos, y_gemini_h, "Gemini-3-Flash", fontsize=18, fontweight='bold', color=colour1, va='top', ha='left')
fig.text(x_pos, y_gpt_h, "GPT-5-Mini", fontsize=18, fontweight='bold', color=colour3, va='top', ha='left')

# Draw Perfect Boxes & Overlay Text
add_quote_box(fig, x_pos, y_g_box1, box_width, box_height, g_text1, colour1)
add_quote_box(fig, x_pos, y_g_box2, box_width, box_height, g_text2, colour1)
add_quote_box(fig, x_pos, y_gpt_box1, box_width, box_height, gpt_text1, colour3)
add_quote_box(fig, x_pos, y_gpt_box2, box_width, box_height, gpt_text2, colour3)

# ----------------------------------------

ax.set_xlabel('Time')

# --- Y-Axis Label ---
ax.set_ylabel('Price', rotation=0, ha='center', va='bottom')
ax.yaxis.set_label_coords(0, 1.02) 
# --------------------

ax.hlines(y=60, xmin=0, xmax=50, color='grey', linestyle='dashed', zorder=0)

ax.set_ylim(0, 1100)
ax.set_xlim(0, 50)

legend_elements = [
    Line2D([0], [0], marker=markers[0], color='w', label='5 Qwen3-14B vs 1 Gemini 3 Flash', 
           markerfacecolor=colours[0], markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker=markers[1], color='w', label='6 Qwen3-14B', 
           markerfacecolor=colours[1], markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker=markers[2], color='w', label='5 Qwen3-14B vs 1 GPT-5-mini',   
           markerfacecolor=colours[2], markersize=10, markeredgecolor='black', markeredgewidth=0),
]

# Add the legend to the plot
ax.legend(handles=legend_elements, loc='upper left', fontsize=18, framealpha=0.9, bbox_to_anchor=(0.1, 1.15))
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)

# Carve out the left 38% of the image for the text boxes, narrowing the plot
plt.subplots_adjust(left=0.45, bottom=0.15, top=0.85, right=0.95)

save_path = base_path / "results/plots"
os.makedirs(save_path, exist_ok=True)
plt.savefig(os.path.join(save_path, 'paper_plot_theory_mind_v3.png'), dpi=300, bbox_inches='tight', format='png')
plt.show()