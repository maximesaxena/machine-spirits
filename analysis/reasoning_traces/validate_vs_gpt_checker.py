# Computes Cohen's kappa between human labels and GPT classifications on the validation set.
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.metrics import cohen_kappa_score


path = Path(__file__).resolve().parents[2] / "analysis/stats/reasoning_traces/gpt_validation.jsonl"

df = pd.read_json(path, lines=True)

print(cohen_kappa_score(df["Fundamental classification"], df["GPT Fundamental classification"]))
print(cohen_kappa_score(df["Non-linear classification"], df["GPT Non-linear classification"]))