import pandas as pd
import numpy as np
import matplotlib.pylab as plt
from matplotlib.patches import Circle
from matplotlib.patches import ConnectionPatch
import pickle
from matplotlib.lines import Line2D

path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\stats\reasoning_traces\master_traces.jsonl"
df = pd.read_json(path, lines=True)
df = df[df["model"] != "6Qwen-Qwen3-14B_no_reasoning"]

####### SPLIT QWEN3-32B INTO BUBBLES AND NO BUBBLES ##############

for row in df[df["model"] == "6Qwen-Qwen3-32B"].itertuples():
    if row.bubble == False:
        df.at[row.Index, "model"] = "6Qwen-Qwen3-32B_no_bubble"
    else:
        df.at[row.Index, "model"] = "6Qwen-Qwen3-32B_bubble"
    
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
bubble_df = master_df[master_df.index.isin(["6Qwen-Qwen3-32B_bubble", "6o3", "6o3-mini", "6Qwen-Qwen3-14B", "6allenai-Olmo-3-7B-Think"])]
plt.scatter(bubble_df['Non-linear classification'], bubble_df['Fundamental classification'], 
            color=red, alpha=0.7, s=70)

bubble_df = master_df[master_df.index.isin(['6gemini-2-5-flash', '6gemini-3-flash-preview', '6gpt-5-mini', '6Qwen-Qwen3-32B_no_bubble'])]
plt.scatter(bubble_df['Non-linear classification'], bubble_df['Fundamental classification'], 
            color=green, alpha=0.7, s=70)

# Annotate points
for i, row in master_df.iterrows():
    if names[i] in ["Gemini 2.5 Flash", "GPT-4o Mini"]:
        plt.annotate(
        names[i], 
        (row['Non-linear classification'], row['Fundamental classification']),
        xytext=(5, -10),             # Offset text by 5 points to the right and up
        textcoords='offset points', 
        fontsize=9,
        alpha=0.8
    )
    else:
        plt.annotate(
            names[i], 
            (row['Non-linear classification'], row['Fundamental classification']),
            xytext=(5, 5),             # Offset text by 5 points to the right and up
            textcoords='offset points', 
            fontsize=9,
            alpha=0.8
        )

# 4. Final formatting
plt.xlabel('Non-linear classification', fontsize=12)
plt.ylabel('Fundamental classification', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.set_ylim(bottom=0, top=1.1)
ax.set_xlim(left=-0.05, right=1)



# 1. Get the exact coordinates for the GPT-4.1 point
gpt41_x = master_df.loc['6gpt-4-1', 'Non-linear classification']
gpt41_y = master_df.loc['6gpt-4-1', 'Fundamental classification']

# 2. Draw a circle around the GPT-4.1 point
circle_radius = 0.012
highlight_circle = Circle((gpt41_x, gpt41_y), radius=circle_radius, fill=False, 
                     color='gray', linestyle='--', linewidth=1.5, zorder=5)
ax.add_patch(highlight_circle)

# 3. Create the inset axes ("the little box") for the NEW plot
# [x0, y0, width, height] in fractions of the main plot (0 to 1)
ax_inset = ax.inset_axes([0.45, 0.32, 0.15, 0.2])

# 4. Plot your DIFFERENT graph inside the inset
file = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\results\experiments\nagents_6\ntimesteps_50\memory_4\temp_1-0\model_6gpt-4-1\6risk_neutral\res_seed_0.pkl"

with open(file, 'rb') as f:
        results = pickle.load(f)
df = results["results_df"]
actual_price = df.iloc[::6]['actual_price']
actual_price.reset_index(drop=True, inplace=True)
actual_price_color = '#1E3A8A'
ax_inset.plot(actual_price.index, actual_price, color=actual_price_color, label='Actual Price', alpha=1, linewidth=2)
ax_inset.axhline(y=60, color='grey', linestyle='dashed', zorder=0)
ax_inset.set_xlabel('Time Step')
ax_inset.set_ylabel('Price')
ax_inset.spines['right'].set_visible(False)
ax_inset.spines['top'].set_visible(False)
ax_inset.set_ylim(0,150)

con = ConnectionPatch(
    xyA=(1.0, 0.0), coordsA=ax_inset.transAxes,             # Bottom-Right corner of the inset box
    xyB=(gpt41_x, gpt41_y + circle_radius), coordsB=ax.transData, # Top edge of the circle
    color="gray", linestyle="--", linewidth=1.5, zorder=4
)
ax_inset.add_artist(con)

# ==============================================================================

# 1. Get the exact coordinates for the GPT-4.1 point
o3mini_x = master_df.loc['6o3-mini', 'Non-linear classification']
o3mini_y = master_df.loc['6o3-mini', 'Fundamental classification']

# 2. Draw a circle around the GPT-4.1 point
circle_radius = 0.012
highlight_circle = Circle((o3mini_x, o3mini_y), radius=circle_radius, fill=False, 
                     color='gray', linestyle='--', linewidth=1.5, zorder=5)
ax.add_patch(highlight_circle)

# 3. Create the inset axes ("the little box") for the NEW plot
# [x0, y0, width, height] in fractions of the main plot (0 to 1)
ax_inset1 = ax.inset_axes([0.65, 0.6, 0.15, 0.2])

# 4. Plot your DIFFERENT graph inside the inset
file = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\results\experiments\nagents_6\ntimesteps_50\memory_4\temp_1-0\model_6o3-mini\6risk_neutral\res_seed_0.pkl"

with open(file, 'rb') as f:
        results = pickle.load(f)
df = results["results_df"]
actual_price = df.iloc[::6]['actual_price']
actual_price.reset_index(drop=True, inplace=True)
actual_price_color = '#1E3A8A'
ax_inset1.plot(actual_price.index, actual_price, color=actual_price_color, label='Actual Price', alpha=1, linewidth=2)
ax_inset1.axhline(y=60, color='grey', linestyle='dashed', zorder=0)
ax_inset1.set_xlabel('Time Step')
ax_inset1.set_ylabel('Price')
ax_inset1.spines['right'].set_visible(False)
ax_inset1.spines['top'].set_visible(False)
ax_inset1.set_ylim(0,1000)

con = ConnectionPatch(
    xyA=(1.0, 0.0), coordsA=ax_inset1.transAxes,             # Bottom-Right corner of the inset box
    xyB=(o3mini_x, o3mini_y + circle_radius), coordsB=ax.transData, # Top edge of the circle
    color="gray", linestyle="--", linewidth=1.5, zorder=4
)
ax_inset1.add_artist(con)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Irrational bubbles', # Change label!
           markerfacecolor=red, markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker='o', color='w', label='Fundamentalists', # Change label!
           markerfacecolor=green, markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker='o', color='w', label='Irrational but no bubbles',   # Change label!
           markerfacecolor=blue, markersize=10, markeredgecolor='black', markeredgewidth=0),
]

# Add the legend to the plot
ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9, bbox_to_anchor=(0.05, 0.7))

plt.tight_layout()
plt.savefig(r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\reasoning_traces\reasoning_classification.png", dpi=300)
plt.show()