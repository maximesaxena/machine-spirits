# CLI entry point for launching bubble market experiments; parses arguments and calls BubbleExperiment.
import numpy as np
import sys
import os
import time
import argparse
from typing import Optional, Tuple, List, Dict, Any
from transformers import set_seed
import traceback
from bubbles_class import *
from utils_bubbles import seed_everything
import ast

parser = argparse.ArgumentParser()
parser.add_argument('--model', default="gemini-3-flash-preview", help="Hugging Face model ID to use.")
parser.add_argument('--repetitions', type=str, default="(0,1)", help="Number of times to repeat the experiment.")
parser.add_argument("--memory", type=int, default=8, help="Number of previous messages to retain in memory (half of paper definition).")
parser.add_argument("--temperature", type=float, default=0.7, help="LLM temperature")
parser.add_argument('--risk', default=0, help="Risk aversion parameter for agents, either 'risk_averse' or 'risk_seeking'")
parser.add_argument('--nsteps', type=int, default=50, help="Number of time steps in the experiment.")
parser.add_argument('--reply_type', type=str, default="normal", help="Normal or explicit user replies for each timestep.")
parser.add_argument('--context_depth', type=str, default="long", help="Include thinking in memory or not")
parser.add_argument('--dividend', type=float, default=3, help="Average dividend in guilders")
parser.add_argument('--ir', type=float, default=0.05, help="Interest rate")
args = parser.parse_args()

llm_models = args.model
repetitions = ast.literal_eval(args.repetitions)
memory = args.memory
temperature = args.temperature
risk_aversion = args.risk
n_steps = args.nsteps
reply_type = args.reply_type
context_depth = args.context_depth
div = args.dividend
ir = args.ir

if "," in llm_models and isinstance(llm_models,str):
    llm_models_list = ast.literal_eval(llm_models)
elif not "," in llm_models and isinstance(llm_models,str):
    llm_models_list = [llm_models]*6
else:
    llm_models_list = llm_models


if isinstance(risk_aversion, str):
    risk_aversion = ast.literal_eval(risk_aversion)

if not isinstance(risk_aversion, list):
    risk_aversion = int(risk_aversion)
    risk_aversion = [risk_aversion]*6
    

if (len(risk_aversion) != len(llm_models_list)):
    raise ValueError("Please check the lengths of your risks and models lists match")

print("This is the model list: \n", llm_models_list)
print("This is the risk list: \n", risk_aversion)


def runner(llm_models: List[str], repetitions: tuple, memory: int, temperature: float, risk_aversion: List[Any], n_steps: int, reply_type: str, context_depth: str) -> None:
    """
    Runner function that loops over a specified number of experiment repetitions.
    Each repetition uses its index as the global seed for reproducibility.
    """
    noise_mean = 3
    noise_sd = 0

    #we need the memory to be even to fit the chat template 
    if memory % 2 != 0:
        raise ValueError("Memory must be an even number.")
    
    try:

        # --- Run Experiments ---
        for expmnt_num in range(repetitions[0], repetitions[1]):
            try:


                def slugify(s: str) -> str:
                    return re.sub(r'\W+', '-', s)

                def canonical_model_string(model_names):
                    counts = Counter(model_names)
                    parts = []
                    for model, count in sorted(counts.items(), key=lambda x: slugify(x[0])):
                        parts.append(f"{count}{slugify(model)}")
                    return "_and_".join(parts)

                def canonical_risk_string(risk_appetites):
                    risk_names = {-1: "risk_averse", 0: "risk_neutral", 1: "risk_seeking"}
                    counts = Counter(risk_appetites)

                    parts = []
                    for r in sorted(counts):  # numeric ordering: -1, 0, 1
                        parts.append(f"{counts[r]}{risk_names[r]}")

                    return "_and_".join(parts)

                # ---------- canonical identifiers ----------

                llm_str = canonical_model_string(llm_models)
                risk_str = canonical_risk_string(risk_aversion)
                temp_str = str(float(temperature)).replace(".", "-")

                # ---------- output path ----------

                path_parts = [
                    r"../results/experiments",
                    f"nagents_{len(llm_models)}",
                    f"ntimesteps_{n_steps}",
                    f"memory_{memory}",
                    f"temp_{temp_str}",
                    f"model_{llm_str}",
                    f"{risk_str}",
                ]

                
                think_model_list = ["Qwen/Qwen3-14B", "allenai/Olmo-3-7B-Think", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "mistralai/Ministral-3-14B-Reasoning-2512"
                            , "nvidia/Llama-3.1-Nemotron-Nano-8B-v1", "Qwen/Qwen3-32B"]
                has_common = not set(llm_models).isdisjoint(think_model_list)

                if context_depth == "long" and has_common:
                    path_parts.append("long")
                
                suffix = "_" + reply_type if not reply_type in ["normal"] else ""
                filename = f"res_seed_{expmnt_num}{suffix}.pkl"
                path_parts.append(filename)

                file_path = os.path.join(*path_parts)

                print(file_path)

                if os.path.exists(file_path):
                    print(f"Directory {file_path} already exists. Skipping experiment {expmnt_num} to avoid overwriting.")
                    continue

                experiment = BubbleExperiment(
                    nsteps=n_steps,
                    model_names=llm_models,
                    risk_appetites=risk_aversion,
                    temperature=temperature,
                    memory=memory,
                    noise_mean=noise_mean,
                    noise_sd=noise_sd,
                    seed=expmnt_num,
                    reply_type=reply_type,
                    context_depth=context_depth)
                
                experiment.run()
                print(f"Experiment {expmnt_num} completed successfully.\n")
        
            except Exception as e:
                print(f"An error occurred during experiment {expmnt_num}: {e}")
                traceback.print_exc()
                print("Continuing to next experiment run...") 
            
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        traceback.print_exc()

runner(llm_models_list, repetitions, memory, temperature, risk_aversion, n_steps, reply_type, context_depth)
