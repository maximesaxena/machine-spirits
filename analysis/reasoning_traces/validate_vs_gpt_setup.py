# Samples 500 reasoning traces and initialises the JSONL file used for GPT cross-validation.
import pandas as pd
import numpy as np
import matplotlib.pylab as plt
from matplotlib.patches import Circle
from matplotlib.patches import ConnectionPatch
import pickle
from pathlib import Path
from matplotlib.lines import Line2D
import json

base_path = Path(__file__).resolve().parents[2]
path = base_path / "analysis/stats/reasoning_traces/master_traces copy.jsonl"
df = pd.read_json(path, lines=True)

test_df = df.sample(n=500)
test_df["GPT Fundamental classification"] = np.nan
test_df["GPT Non-linear classification"] = np.nan

path_val = base_path / "analysis/stats/reasoning_traces/gpt_validation.jsonl"

test_df.to_json(path_val, orient='records', lines=True)