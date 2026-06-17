# Scores AIME 2025 answers from CSV results: compares agent answers against ground truth.
import numpy as np
import pandas as pd
from pathlib import Path

base_path = Path(__file__).resolve().parents[1]
path = base_path / "AIME25/o3_aime25_final.csv"
df = pd.read_csv(path, index_col=0)


cols = [f"question_{question}_agent_answer_{seed}" for question in range(30) for seed in range(10)]

df_check = pd.DataFrame(index=df.index, columns=cols)

for row in df_check.index:
      for question in range(30):
            for seed in range(10):
                   if pd.isna(df.loc[row, f"question_{question}_agent_answer_{seed}"]):
                        continue
                   else:
                        df_check.loc[row, f"question_{question}_agent_answer_{seed}"] = df.loc[row, f"question_{question}_agent_answer_{seed}"] == df.loc[row, f"answer_{question}"]

print(df_check.mean(axis=1))