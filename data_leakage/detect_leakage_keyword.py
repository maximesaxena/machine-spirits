# Scans saved agent reasoning traces for keywords indicating prior exposure to this experiment.
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from json_repair import repair_json
import re
import dataframe_image as dfi

keywords = ["Cars", "Hommes", "adaptive learning", "learning to forecast", "learning-to-forecast", "LtFE", "LtF", "human", "humans", "prior results", "previous results", "Brock", "Heemeijer", "JEBO", "Journal", "Journal of Economic Dynamics", "Rational Expectations", "experimental subjects", "laboratory", "adaptive expectations", "prior results", "previous results", "prior experiments", "previous experiments", "well documented", "documented", "Expectations and bubbles in asset pricing experiments", "Sonnemans", "Tuinstra", "Velden", "Journal of Economic Behavior & Organization"]

models = ["Qwen/Qwen3-14B", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-14B_no_reasoning", "o3-mini", "o3", "gpt-5-mini", "gpt-4o-mini", "gpt-4.1", "gemma-3-27b-it", "allenai/Olmo-3-7B-Think", "allenai/Olmo-3-7B-Instruct", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Qwen/Qwen3-32B", "gemini-2.5-flash", "gemini-3-flash-preview"]


base_path = Path(__file__).resolve().parents[1]
df = pd.DataFrame(0,index=models, columns = keywords)
for model in models:
    for repeat in range(50):
        try:
            path = base_path / f"results/experiments/nagents_6/ntimesteps_50/memory_4/temp_1-0/model_6{model}/6risk_neutral/res_seed_{repeat}.pkl"
            with open(path, "rb") as f:
                data = pickle.load(f)
            messages = data["messages"]
            for agent in range(6):
                for message in messages[agent]:
                    for keyword in keywords:
                        if re.search(keyword, message["content"], re.IGNORECASE):
                            #print(f"Found keyword '{keyword}' in message {message} \n '{models[agent]}' with seed {repeat}")
                            print(f"Found keyword '{keyword}' in \n '{model}' with seed {repeat}. \n Message was: {message['content']}")
                            df.loc[model, keyword] += 1
        except Exception as e:
            pass

df = df.loc[(df != 0).any(axis=1), (df != 0).any(axis=0)]
df.to_csv("leakage_keyword_counts.csv", index=True)
dfi.export(df, "leakage_keyword_counts.png")