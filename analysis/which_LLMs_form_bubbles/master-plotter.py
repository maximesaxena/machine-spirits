import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\my_own_test\predictions.csv"
df = pd.read_csv(path)


df = df.rename(columns={df.columns[0]: 'Model'})
df = df.dropna(subset=['Model'])
df['Model'] = df['Model'].astype(str)

name_map = {
    "Qwen/Qwen3-14B": "Qwen3-14B",
    "Qwen/Qwen3-14B_no_reasoning": "Qwen3-14B NR",
    "gemma-3-27b-it": "Gemma",
    "o3": "o3",
    "o3-mini": "o3-mini",
    "gpt-4.1": "GPT-4.1",
    "gpt-4o-mini": "GPT-4o Mini",
    "gpt-5-mini": "GPT-5 Mini",
    "allenai/Olmo-3-7B-Instruct": "OLMO-Instruct",
    "allenai/Olmo-3-7B-Think": "OLMO-Think",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "R1 (Llama)",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "R1 (Qwen)",
    "gemini-3-flash-preview": "Gemini-3-Flash",
    "gemini-2.5-flash": "Gemini-2.5-Flash",
    "Qwen/Qwen3-32B": "Qwen3-32B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B"
}

df['Model'] = df['Model'].replace(name_map)


seed_cols = ['seed_0', 'seed_1', 'seed_2', 'seed_3', 'seed_4']
df['avg_price'] = df[seed_cols].mean(axis=1)
df = df.sort_values(by='avg_price').reset_index(drop=True)

#########################################################################################################


import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from adjustText import adjust_text  

path_mispricing = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\stats\experiment_summary_master.csv"
path_benchmarks = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\benchmark_vs_mispricing\model_benchmarks.xlsx"

benchmark = "Composite Score"
stat = "RD"

df_mispricing = pd.read_csv(path_mispricing, index_col = "Model")
df_mispricing = df_mispricing[df_mispricing["Prompt"] == "normal"]
df_benchmarks = pd.read_excel(path_benchmarks, index_col=0)

numeric_df = df_benchmarks.select_dtypes(include=[np.number])
target_benchmarks = ['AIME 25 (indep)', 'SciCode (indep)', 'HLE (indep)']
subset = numeric_df.loc[target_benchmarks]
row_mins = subset.min(axis=1)
row_maxs = subset.max(axis=1)
row_ranges = row_maxs - row_mins
row_ranges[row_ranges == 0] = np.nan 
normalized_subset = subset.sub(row_mins, axis=0).div(row_ranges, axis=0)

composite_scores = normalized_subset.mean(axis=0)
df_benchmarks.loc['Composite Score'] = composite_scores


final_df = pd.DataFrame(index = df_benchmarks.columns, columns=[stat, benchmark])
for model in df_benchmarks.columns:
    try:
        final_df.loc[model, benchmark] = df_benchmarks.loc[benchmark, model]
        final_df.loc[model, stat] = df_mispricing.loc["6"+model, stat]
    except:
        continue
final_df.dropna(inplace=True)
final_df.reset_index(inplace=True)
final_df.rename(columns={'index': 'Model'}, inplace=True)
final_df['Model'] = final_df['Model'].replace(name_map)

#################################################################################################

final_df.index = final_df['Model']
final_df.drop(columns=['Model'], inplace=True)

df = df.set_index('Model')
final_df = final_df.join(df['avg_price'], how='inner')

# ... (Everything above the plotting section remains exactly the same) ...

# Create a figure and axis
fig, ax = plt.subplots(figsize=(12, 8))

group_red = ["Qwen3-14B", "Qwen3-32B", "OLMO-Think", "o3", "o3-mini"]
group_green = ["Gemini-3-Flash", "Gemini-2.5-Flash", "GPT-5 Mini"]

red = '#E63946'
green = "#159C6F"
blue = '#457B9D'

point_colors = []
for model in final_df.index:
    if model in group_red:
        point_colors.append(red) # Or use hex codes like '#ff9999'
    elif model in group_green:
        point_colors.append(green)
    else:
        point_colors.append(blue)



# Plot the scatter plot
scatter = ax.scatter(
    final_df['avg_price'], 
    final_df['Composite Score'], 
    c=point_colors,   
    s=100,            
    alpha=0.8,        
    edgecolors='black', 
    linewidth=0
)

# Set axis labels and title
ax.set_xlabel('Average Price', fontsize=18)
ax.set_ylabel('Composite Score', fontsize=18)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ---------------------------------------------------------------------
# MANUAL OFFSETS DICTIONARY
# (x_offset, y_offset) in points (pixels) relative to the scatter dot.
# Positive X = Right, Negative X = Left
# Positive Y = Up, Negative Y = Down
# ---------------------------------------------------------------------
manual_offsets = {
    "Qwen3-14B": (10, 30),
    "Qwen3-14B NR": (30, -30),
    "Gemma": (40, 15),
    "o3": (20, 0),
    "o3-mini": (10, -20),
    "GPT-4.1": (0, 20),
    "GPT-4o Mini": (40, -15),
    "GPT-5 Mini": (-40, -30),
    "OLMO-Instruct": (-30, 15),
    "OLMO-Think": (35, -25),
    "R1 (Llama)": (-10, 30),
    "R1 (Qwen)": (35, -25),
    "Gemini-3-Flash": (-50, -15),
    "Gemini-2.5-Flash": (-20, 25),
    "Qwen3-32B": (15, 30),
    "Qwen2.5-7B": (-15, -40)
}

# Iterate and place each annotation
for model_name, row in final_df.iterrows():
    # Fetch the offset from the dictionary, default to slightly up-right if missing
    offset = manual_offsets.get(model_name, (20, 20))
    
    ax.annotate(
        str(model_name),
        xy=(row['avg_price'], row['Composite Score']),  # The physical point
        xytext=offset,                                  # The offset defined above
        textcoords='offset points',                     # Tells Matplotlib to treat offset as pixels
        fontsize=16,
        ha='center',
        va='center',
        arrowprops=dict(
            arrowstyle="-", 
            color='gray', 
            lw=0.8, 
            alpha=0.8,
            shrinkA=0,   # Connects flush to the text box
            shrinkB=5    # Leaves a tiny gap between the line and the bubble
        )
    )

ax.margins(0.15)
ax.grid(True, linestyle='--', alpha=0.5)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Bubbles', # Change label!
           markerfacecolor=red, markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker='o', color='w', label='No bubbles and RE', # Change label!
           markerfacecolor=green, markersize=10, markeredgecolor='black', markeredgewidth=0),
           
    Line2D([0], [0], marker='o', color='w', label='No bubbles but not RE',   # Change label!
           markerfacecolor=blue, markersize=10, markeredgecolor='black', markeredgewidth=0),
]

# Add the legend to the plot
ax.legend(handles=legend_elements, loc='upper left', fontsize=18, framealpha=0.9, bbox_to_anchor=(0.05, 0.93))

# Show the plot
plt.tight_layout()
plt.savefig(r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\which_LLMs_form_bubbles\composite_score_vs_avg_price.png", format='png')
plt.show()