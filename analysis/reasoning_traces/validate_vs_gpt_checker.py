import numpy as np
import pandas as pd
import pickle
from sklearn.metrics import cohen_kappa_score


path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\stats\reasoning_traces\gpt_validation.jsonl"

df = pd.read_json(path, lines=True)

print(cohen_kappa_score(df["Fundamental classification"], df["GPT Fundamental classification"]))
print(cohen_kappa_score(df["Non-linear classification"], df["GPT Non-linear classification"]))