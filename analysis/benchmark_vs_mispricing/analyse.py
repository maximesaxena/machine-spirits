# Plots composite benchmark score (AIME25/SciCode/HLE) against RD mispricing for each model.
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from adjustText import adjust_text

name_map = {
    "Qwen/Qwen3-14B": "Qwen3-14B",
    "gemma-3-27b-it": "   Gemma",
    "o3": " o3",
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
    "Qwen/Qwen3-32B": "Qwen3-32B"
}

base_path = Path(__file__).resolve().parents[2]
path_mispricing = base_path / "analysis/stats/experiment_summary_master.csv"
path_benchmarks = base_path / "analysis/benchmark_vs_mispricing/model_benchmarks.xlsx"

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
print(df_benchmarks.iloc[-1,-10:])

final_df = pd.DataFrame(index = df_benchmarks.columns, columns=[stat, benchmark])
for model in df_benchmarks.columns:
    try:
        final_df.loc[model, benchmark] = df_benchmarks.loc[benchmark, model]
        final_df.loc[model, stat] = df_mispricing.loc["6"+model, stat]
    except:
        continue
final_df.dropna(inplace=True)
print(final_df)

#highlight_models = ["Qwen/Qwen3-14B", "Qwen/Qwen3-14B_no_reasoning", "gpt-5-mini"]
highlight_models = ["allenai/Olmo-3-7B-Think", "Qwen/Qwen3-14B","Qwen/Qwen3-32B", "o3", "o3-mini"]
# Plotting
plt.figure(figsize=(10, 6))

# Plot all points
normal_df = final_df[~final_df.index.isin(highlight_models) & ~final_df.index.isin(["gemini-3-flash-preview", "gemini-2.5-flash", "gpt-5-mini"])]
plt.scatter(normal_df[benchmark], normal_df[stat], color='blue', alpha=0.5, label='Irrational but no bubbles')

# Highlight specific points
highlight_df = final_df[final_df.index.isin(highlight_models)]
plt.scatter(highlight_df[benchmark], highlight_df[stat], color='red', label='Irrational bubbles')

# Highlight specific points
highlight_df = final_df[final_df.index.isin(["gemini-3-flash-preview", "gemini-2.5-flash", "gpt-5-mini"])]
plt.scatter(highlight_df[benchmark], highlight_df[stat], color='green', label='Rational behaviour')

# 1. Create a list to store the text objects
texts = []

# 2. Add text objects to the list instead of annotating directly with offsets
for i, txt in enumerate(final_df.index):
    x = final_df[benchmark][i]
    y = final_df[stat][i]
    label = name_map[txt]
    
    if txt in highlight_models:
        t = plt.text(x, y, label, fontweight='bold', color='red')
    elif txt in ["gemini-3-flash-preview", "gemini-2.5-flash", "gpt-5-mini"]:
        t = plt.text(x, y, label, fontweight='bold', color='green')
    else:
        t = plt.text(x, y, label, fontsize=8, alpha=0.7)
    texts.append(t)

# 3. Call adjust_text on your list of text objects
# The arrowprops dictionary draws a faint line if a label has to be moved far from its point
adjust_text(texts, arrowprops=dict(arrowstyle='-', color='gray', lw=0.6, alpha=0.7))

plt.xlabel(benchmark)
plt.ylabel(stat)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.margins(0.05)

ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# (Optional) ensure ticks only on the remaining spines
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')
plt.tight_layout()
save_folder = base_path / "analysis/benchmark_vs_mispricing"
plt.savefig(save_folder / f'{stat}_vs_{benchmark.replace(" ", "_")}_plot.svg', format='svg')
plt.show()