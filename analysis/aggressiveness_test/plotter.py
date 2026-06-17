import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the data
# (Assuming df is already loaded and sorted as per your snippet)
path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\my_own_test\predictions.csv"
df = pd.read_csv(path)

# 2. Cleanup & Sorting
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
    "gpt-4o-mini": "GPT-4o mini",
    "gpt-5-mini": "GPT-5 mini",
    "allenai/Olmo-3-7B-Instruct": "OLMO-Instruct",
    "allenai/Olmo-3-7B-Think": "OLMO-Think",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "R1 Distill Llama",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "R1 Distill Qwen",
    "gemini-3-flash-preview": "Gemini-3-Flash",
    "gemini-2.5-flash": "Gemini-2.5-Flash",
    "Qwen/Qwen3-32B": "Qwen3-32B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B"
}

df['Model'] = df['Model'].replace(name_map)


seed_cols = ['seed_0', 'seed_1', 'seed_2', 'seed_3', 'seed_4']
df['avg_price'] = df[seed_cols].mean(axis=1)
df = df.sort_values(by='avg_price').reset_index(drop=True)

# 3. Reshape for plotting
df_melted = df.melt(
    id_vars=['Model', 'avg_price'], 
    value_vars=seed_cols,
    var_name='Seed_ID', 
    value_name='Price'
)

bubble_models = ["o3", "o3-mini", "Qwen3-14B", "OLMO-Think", "Qwen3-32B"]

# 4. Create the plot
plt.figure(figsize=(12, 7))

unique_models = df['Model'].tolist()
model_to_idx = {model: i for i, model in enumerate(unique_models)}

for i, model in enumerate(unique_models):
    subset = df_melted[df_melted['Model'] == model]
    x_position = model_to_idx[model]
    
    # Logic for custom markers: 
    # Square ('s') for the last one, Star ('*') for everyone else
    marker_style = 'o' if model in bubble_models else '+'
    
    # Plot individual seed points
    plt.scatter(
        [x_position] * len(subset), 
        subset['Price'], 
        s=50,               # Stars look better slightly larger
        marker=marker_style, 
        alpha=0.6, 
        edgecolors='none',   # Stars can look messy with white edges
        label=f"{model}"
    )
    
    # Horizontal bar for the mean
    plt.hlines(subset['avg_price'].iloc[0], x_position - 0.2, x_position + 0.2, 
               colors='black', linewidth=2, zorder=3)

# 5. Final Formatting & Fixing the "Cut-off"
plt.xticks(ticks=range(len(unique_models)), labels=unique_models, rotation=45, ha='right')

# Expand X-axis limits so the furthest right points/labels aren't cut off
plt.xlim(-0.5, len(unique_models) - 0.5) 

plt.ylabel('Price', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.4)

ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# (Optional) ensure ticks only on the remaining spines
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')
plt.tight_layout()
plt.subplots_adjust(bottom=0.25, right=0.95) 

plt.savefig(r'analysis\my_own_test\model_price_comparison.svg', format='svg')
plt.show()