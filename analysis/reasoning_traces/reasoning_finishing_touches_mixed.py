# Scatter plot of fundamental vs non-linear classification rate per model (mixed markets only).
import pandas as pd
import numpy as np
import matplotlib.pylab as plt
from matplotlib.patches import Circle
from matplotlib.patches import ConnectionPatch
import pickle
from pathlib import Path
from matplotlib.lines import Line2D

base_path = Path(__file__).resolve().parents[2]
path = base_path / "analysis/stats/reasoning_traces/master_traces_mixed_markets.jsonl"
df = pd.read_json(path, lines=True)

####### SPLIT QWEN3-32B INTO BUBBLES AND NO BUBBLES ##############
bubble_list = []
for row in df.itertuples():
    if row.bubble == False:
        df.at[row.Index, "model"] = f"{df.at[row.Index, "model"]}_no_bubble"
    else:
        df.at[row.Index, "model"] = f"{df.at[row.Index, "model"]}_bubble"
        bubble_list.append(df.at[row.Index, "model"])
    
###############################################################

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

##################### FIRST DO THE NONLINEAR THINKING ###############################

df_nonlinear = df[df["timestep"] > 3]
agg_dict_nonlinear = {"Non-linear classification":"mean"}
nonlinear_grouped = df_nonlinear.groupby("model").agg(agg_dict_nonlinear)

###################### THEN DO FUNDAMENTAL #########################################

df_fundamental = df[df["timestep"] < 5]
agg_dict_fundamental = {"Fundamental classification":"mean"}
fundamental_grouped = df_fundamental.groupby("model").agg(agg_dict_fundamental)


master_df = pd.concat([nonlinear_grouped, fundamental_grouped], axis=1)

plt.figure(figsize=(14, 9))

red = '#E63946'
green = "#159C6F"
blue = '#457B9D'

# Plot all points (default blue)
plt.scatter(master_df['Non-linear classification'], master_df['Fundamental classification'], 
            color=blue, alpha=0.7, s=50)

# Overwrite bubble points (red)
bubble_df = master_df[master_df.index.isin(bubble_list)]
plt.scatter(bubble_df['Non-linear classification'], bubble_df['Fundamental classification'], 
            color=red, alpha=0.7, s=70)

# bubble_df = master_df[master_df.index.isin(['6gemini-2-5-flash', '6gemini-3-flash-preview', '6gpt-5-mini', '6Qwen-Qwen3-32B_no_bubble'])]
# plt.scatter(bubble_df['Non-linear classification'], bubble_df['Fundamental classification'], 
#             color=green, alpha=0.7, s=70)

# Annotate points
# for i, row in master_df.iterrows():
#     if i in ["Gemini 2.5 Flash", "GPT-4o Mini"]:
#         plt.annotate(
#         i, 
#         (row['Non-linear classification'], row['Fundamental classification']),
#         xytext=(5, -10),             # Offset text by 5 points to the right and up
#         textcoords='offset points', 
#         fontsize=9,
#         alpha=0.8
#     )
#     else:
#         plt.annotate(
#             i, 
#             (row['Non-linear classification'], row['Fundamental classification']),
#             xytext=(5, 5),             # Offset text by 5 points to the right and up
#             textcoords='offset points', 
#             fontsize=9,
#             alpha=0.8
#         )

# 4. Final formatting
plt.xlabel('Non-linear classification', fontsize=12)
plt.ylabel('Fundamental classification', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.set_ylim(bottom=0, top=1.1)
ax.set_xlim(left=-0.05, right=1)


legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Irrational bubbles',           markerfacecolor=red, markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker='o', color='w', label='Fundamentalists',           markerfacecolor=green, markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker='o', color='w', label='Irrational but no bubbles',             markerfacecolor=blue, markersize=10, markeredgecolor='black', markeredgewidth=0),
]

# Add the legend to the plot
ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9, bbox_to_anchor=(0.05, 0.7))

plt.tight_layout()
plt.savefig(base_path / "analysis/reasoning_traces/reasoning_classification_mixed_markets.png", dpi=300)
plt.show()