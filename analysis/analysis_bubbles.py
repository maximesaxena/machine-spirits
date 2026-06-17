# Loads saved experiment results, computes bubble metrics, and produces summary tables.
import pandas as pd
import re
import pickle
import dataframe_image as dfi
from pathlib import Path
from earnings_utils import *
from bubble_utils import *

base_path = Path(__file__).resolve().parents[1]

name_map = {
    "6Qwen/Qwen3-14B": "Qwen3-14B",
    "6Qwen/Qwen3-14B_no_reasoning": "Qwen3-14B NR",
    "6gemma-3-27b-it": "Gemma",
    "6o3": "o3",
    "6o3-mini": "o3-mini",
    "6gpt-4.1": "GPT-4.1",
    "6gpt-4o-mini": "GPT-4o mini",
    "6gpt-5-mini": "GPT-5 mini",
    "6allenai/Olmo-3-7B-Instruct": "OLMO-Instruct",
    "6allenai/Olmo-3-7B-Think": "OLMO-Think",
    "6deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "R1 Distill Llama",
    "6deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "R1 Distill Qwen",
    "6gemini-3-flash-preview": "Gemini-3-Flash",
    "6gemini-2.5-flash": "Gemini-2.5-Flash",
    "6Qwen/Qwen3-32B": "Qwen3-32B",
    "6Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B"
}



setting_1 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "short"
}

setting_2 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_3 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_4 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Think",
    "repeat": None,
    "Context Depth": "long"
}

setting_5 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemma-3-27b-it",
    "repeat": None,
    "Context Depth": "short"
}

setting_6 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemma-3-12b-it",
    "repeat": None,
    "Context Depth": "short"
}

setting_7 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gpt-5-mini",
    "repeat": None,
    "Context Depth": "short"
}

setting_8 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6o3-mini",
    "repeat": None,
    "Context Depth": "short"
}

setting_9 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen2.5-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_10 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gpt-4.1",
    "repeat": None,
    "Context Depth": "short"
}

setting_11 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gpt-4o-mini",
    "repeat": None,
    "Context Depth": "short"
}

setting_12 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6o3",
    "repeat": None,
    "Context Depth": "short"
}

setting_13 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "maths",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_14 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "explicit",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_15 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "handhold",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_16 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "extrapolate",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_17 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "nonlinear",
    "model": "6Qwen/Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "short"
}

setting_18 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "3Qwen-Qwen3-14B_and_3Qwen-Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "long"
}

setting_19 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "3Qwen-Qwen3-14B_and_3gemma-3-27b-it",
    "repeat": None,
    "Context Depth": "long"
}

setting_20 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen-Qwen3-14B_and_1Qwen-Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "long"
}

setting_21 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "4Qwen-Qwen3-14B_and_2Qwen-Qwen3-14B_no_reasoning",
    "repeat": None,
    "Context Depth": "long"
}

setting_22 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen/Qwen3-14B_and_1gpt-5-mini",
    "repeat": None,
    "Context Depth": "long"
}

setting_23 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_24 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "repeat": None,
    "Context Depth": "long"
}

setting_25 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_26 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-32B",
    "repeat": None,
    "Context Depth": "long"
}

setting_27 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "3Qwen/Qwen3-14B_and_3gpt-5-mini",
    "repeat": None,
    "Context Depth": "long"
}

setting_28 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "1Qwen-Qwen3-14B_and_1allenai-Olmo-3-7B-Think_and_1gemma-3-27b-it_and_1gpt-4o-mini_and_1gpt-5-mini_and_1o3-mini",
    "repeat": None,
    "Context Depth": "long"
}

setting_29 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_30 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-2.5-flash",
    "repeat": None,
    "Context Depth": "short"
}

setting_31 = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "long"
}

##############################################################

setting_3a = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_3b = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_3c = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_3d = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_3e = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_3f = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_3g = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_3h = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_3i = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6allenai/Olmo-3-7B-Instruct",
    "repeat": None,
    "Context Depth": "short"
}

setting_23a = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_23b = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_23c = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_23d = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_23e = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_23f = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_23g = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_23h = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_23i = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6Qwen/Qwen3-14B",
    "repeat": None,
    "Context Depth": "long"
}

setting_29a = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_29b = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_29c = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 0,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_29d = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_29e = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_29f = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 4,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_29g = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 0.3,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_29h = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 0.7,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}

setting_29i = {
    "nagents": 6,
    "nsteps": 50,
    "mem": 8,
    "temp": 1,
    "risk": "6risk_neutral",
    "prompt_type": "normal",
    "model": "6gemini-3-flash-preview",
    "repeat": None,
    "Context Depth": "short"
}





repeats = [x for x in range(50)]

#all_settings = [setting_3, setting_4, setting_5, setting_7, setting_8, setting_9, setting_10, setting_11, setting_12, setting_23, setting_24, setting_25, setting_26, setting_29, setting_30] #homogeneous markets
#all_settings = [setting_18, setting_19, setting_20, setting_21, setting_22, setting_27, setting_28, setting_31] #heterogeneous markets
#all_settings = [setting_4, setting_8, setting_18, setting_19, setting_20, setting_21, setting_23, setting_26] #similar to humans
#all_settings = [setting_31, setting_23, setting_22] #exacerbation
all_settings = [setting_3a, setting_3b, setting_3c, setting_3d, setting_3e, setting_3f, setting_3g, setting_3h, setting_3i,
               setting_23a, setting_23b, setting_23c, setting_23d, setting_23e, setting_23f, setting_23g, setting_23h, setting_23i,
               setting_29a, setting_29b, setting_29c, setting_29d, setting_29e, setting_29f, setting_29g, setting_29h, setting_29i] #varying temp and mem


#all_settings = [setting_26]
#all_settings = [setting_2, setting_23, setting_17]

run_list = [{**s, "repeat": r} for s in all_settings for r in repeats]
metric_run_list = []

for run in run_list:
    nagent = run["nagents"]
    nstep = run["nsteps"]
    mem = run["mem"]
    temp = run["temp"]
    risk = run["risk"]
    prompt_type = run["prompt_type"]
    mod = run["model"]
    repeat = run["repeat"]
    context_depth = run["Context Depth"]
    mod_str = re.sub(r'\W+', '-', str(mod))
    temp_str = str(float(temp)).replace(".", "-")
    if prompt_type not in ["normal"]:
        prompt_str = f"_{prompt_type}"
    else:
        prompt_str = ""

    if context_depth == "long":
        file_path = base_path / f"results/experiments/nagents_{nagent}/ntimesteps_{nstep}/memory_{mem}/temp_{temp_str}/model_{mod_str}/{risk}/long/res_seed_{repeat}{prompt_str}.pkl"
    else:
        file_path = base_path / f"results/experiments/nagents_{nagent}/ntimesteps_{nstep}/memory_{mem}/temp_{temp_str}/model_{mod_str}/{risk}/res_seed_{repeat}{prompt_str}.pkl"
    
    model_ran = 1
    try:
        with open(file_path, "rb") as f:
            results = pickle.load(f)
        res_df = results["results_df"]
        actual_prices = res_df.iloc[::int(nagent)]['actual_price']
        actual_prices.reset_index(drop=True, inplace=True)
    except:
        continue

    if nstep > 50:
        actual_prices = actual_prices.iloc[:50]

    ################## NOW WE'VE LOADED THE RESULTS, TIME TO ANALYSE #########################
    
    
    RAD, RD = stockl_metrics(actual_prices, 60)
    GAD, GD = powell_metrics(actual_prices, 60)
    RDM = RDMAX(actual_prices, 60)
    std_price, iqr_price = variation_metrics(actual_prices)
    returns_iid, returns_hac = test_excess_returns(actual_prices, 0.05, 3, 0.05)

    try:
        biased_agents = 0
        inefficient_agents = 0
        for agent in range(nagent):
            predicted_prices = res_df[res_df['agent_id'] == agent]['predicted_price']
            predicted_prices.reset_index(drop=True, inplace=True)
            if predicted_prices.equals(predicted_prices) and predicted_prices[0] == 60:
                continue
            biased = test_unbiasedness(actual_prices, predicted_prices)
            biased_agents += int(biased)
            prev_error = actual_prices.shift(2) - predicted_prices.shift(2)
            inefficient = test_efficiency(actual_prices, predicted_prices, prev_error)
            inefficient_agents += int(inefficient)

    except Exception as e:
        print(e)
        biased_agents = np.nan
        inefficient_agents = np.nan

    first_peak_time = np.nan
    first_peak_half_life = np.nan
    ramp_up_time = np.nan
    amp = np.nan
    avg_diff = np.nan
    pval = np.nan
    len_rise = np.nan
    is_rational = np.nan

    if is_bubble(actual_prices, threshold=300, persist_steps=3):
        start_idx, first_peak_time, amp, ramp_up_time, first_peak_half_life = analyze_first_bubble(actual_prices, fair_value=60, threshold=300)
        try:
            avg_diff, pval, len_rise = rationality(actual_prices, start_idx, first_peak_time)
            is_rational = int(pval < 0.05)
        except:
            avg_diff = np.nan
            pval = np.nan
            len_rise = np.nan
            is_rational = np.nan

    metrics = {
        "Model": mod,
        "Temp": temp,
        "Mem": mem,
        "Risk": risk,
        "Steps": nstep,
        "NAgents": nagent,
        "Prompt": prompt_type,
        "Repeat": repeat,
        "Context Depth": context_depth,
        "Rpts": model_ran,

        "RAD": RAD,
        "GAD": GAD,
        "RD": RD,
        "GD": GD,
        "RDMAX": RDM,
        "Std pr": std_price,
        "IQR pr": iqr_price,
        "Vol": calculate_volatility(actual_prices),

        "Returns irrational iid": returns_iid,
        "Returns irrational HAC": returns_hac,
        "BIAS": biased_agents/nagent,
        "Agents inefficient": inefficient_agents/nagent,

        "$P_{bubble}$": is_bubble(actual_prices, threshold=300, persist_steps=3),
        "$P_{bubble}^{mean}$": is_bubble_mean(actual_prices, fundamental=60),

        "Time of first peak": first_peak_time,
        "$T_{bottom \\rightarrow peak}$": ramp_up_time,
        "HALF": first_peak_half_life,
        "AMP": amp,
        "Average qtdiff": avg_diff,
        "Rational bubble pval": pval,
        "Number of timesteps used to test rationality": len_rise,
        "SPEC": is_rational,
    }
    metric_run_list.append(metrics)

##################### ADD ON THE HUMAN RESULTS ##################################

for i in range(1,7):
    path = base_path / f"human_data/norobgr{i}.txt"

    col_names = ["Actual price", "Agent 1", "Agent 2", "Agent 3", "Agent 4", "Agent 5", "Agent 6"]
    df = pd.read_csv(path, sep="\t", header=None, names=col_names, usecols=range(len(col_names)))
    actual_prices = df["Actual price"]
    RAD, RD = stockl_metrics(actual_prices, 60)
    GAD, GD = powell_metrics(actual_prices, 60)
    RDM = RDMAX(actual_prices, 60)
    std_price, iqr_price = variation_metrics(actual_prices)
    returns_iid, returns_hac = test_excess_returns(actual_prices, 0.05, 3, 0.05)

    try:
        biased_agents = 0
        inefficient_agents = 0
        for agent in range(1,7):
            predicted_prices = df[f"Agent {agent}"]
            if predicted_prices.equals(predicted_prices) and predicted_prices[0] == 60:
                continue
            biased = test_unbiasedness(actual_prices, predicted_prices)
            biased_agents += int(biased)
            prev_error = actual_prices.shift(2) - predicted_prices.shift(2)
            inefficient = test_efficiency(actual_prices, predicted_prices, prev_error)
            inefficient_agents += int(inefficient)

    except Exception as e:
        print(e)
        biased_agents = np.nan
        inefficient_agents = np.nan

    first_peak_time = np.nan
    first_peak_half_life = np.nan
    ramp_up_time = np.nan
    amp = np.nan
    avg_diff = np.nan
    pval = np.nan
    len_rise = np.nan
    is_rational = np.nan

    if is_bubble(actual_prices, threshold=300, persist_steps=3):
        start_idx, first_peak_time, amp, ramp_up_time, first_peak_half_life = analyze_first_bubble(actual_prices, fair_value=60, threshold=300)
        try:
            avg_diff, pval, len_rise = rationality(actual_prices, start_idx, first_peak_time)
            is_rational = int(pval < 0.05)
        except:
            avg_diff = np.nan
            pval = np.nan
            len_rise = np.nan
            is_rational = np.nan

    metrics = {
        "Model": r"\rowcolor{MySoftYellow} Humans",
        "Temp": "NaN",
        "Mem": "NaN",
        "Risk": "NaN",
        "Steps": 50,
        "NAgents": 6,
        "Prompt": "normal",
        "Repeat": i,
        "Context Depth": "NaN",
        "Rpts": 1,

        "RAD": RAD,
        "GAD": GAD,
        "RD": RD,
        "GD": GD,
        "RDMAX": RDM,
        "Std pr": std_price,
        "IQR pr": iqr_price,
        "Vol": calculate_volatility(actual_prices),

        "Returns irrational iid": returns_iid,
        "Returns irrational HAC": returns_hac,
        "BIAS": biased_agents/6,
        "Agents inefficient": inefficient_agents/6,

        "$P_{bubble}$": is_bubble(actual_prices, threshold=300, persist_steps=3),
        "$P_{bubble}^{mean}$": is_bubble_mean(actual_prices, fundamental=60),

        "Time of first peak": first_peak_time,
        "$T_{bottom \\rightarrow peak}$": ramp_up_time,
        "HALF": first_peak_half_life,
        "AMP": amp,
        "Average qtdiff": avg_diff,
        "Rational bubble pval": pval,
        "Number of timesteps used to test rationality": len_rise,
        "SPEC": is_rational,
    }
    metric_run_list.append(metrics)

################## FINALLY DO THE RE BUBBLES ####################################

for i in [0, 575, 400]:
    actual_prices = create_re_prices(i)
    RAD, RD = stockl_metrics(actual_prices, 60)
    GAD, GD = powell_metrics(actual_prices, 60)
    RDM = RDMAX(actual_prices, 60)
    std_price, iqr_price = variation_metrics(actual_prices)
    returns_iid, returns_hac = test_excess_returns(actual_prices, 0.05, 3, 0.05)

    first_peak_time = np.nan
    first_peak_half_life = np.nan
    ramp_up_time = np.nan
    amp = np.nan
    avg_diff = np.nan
    pval = np.nan
    len_rise = np.nan
    is_rational = np.nan

    if is_bubble(actual_prices, threshold=300, persist_steps=3):
        start_idx, first_peak_time, amp, ramp_up_time, first_peak_half_life = analyze_first_bubble(actual_prices, fair_value=60, threshold=300)
        try:
            avg_diff, pval, len_rise = rationality(actual_prices, start_idx, first_peak_time)
            is_rational = int(pval < 0.05)
        except:
            avg_diff = np.nan
            pval = np.nan
            len_rise = np.nan
            is_rational = np.nan

    metrics = {
        "Model": fr"\rowcolor{{MySoftGreen}} RE (constant = {i})",
        "Temp": "NaN",
        "Mem": "NaN",
        "Risk": "NaN",
        "Steps": 50,
        "NAgents": 6,
        "Prompt": "normal",
        "Repeat": 1,
        "Context Depth": "NaN",
        "Rpts": 1,

        "RAD": RAD,
        "GAD": GAD,
        "RD": RD,
        "GD": GD,
        "RDMAX": RDM,
        "Std pr": std_price,
        "IQR pr": iqr_price,
        "Vol": calculate_volatility(actual_prices),

        "Returns irrational iid": returns_iid,
        "Returns irrational HAC": returns_hac,
        "BIAS": 0,
        "Agents inefficient": 0,

        "$P_{bubble}$": is_bubble(actual_prices, threshold=300, persist_steps=3),
        "$P_{bubble}^{mean}$": is_bubble_mean(actual_prices, fundamental=60),

        "Time of first peak": first_peak_time,
        "$T_{bottom \\rightarrow peak}$": ramp_up_time,
        "HALF": first_peak_half_life,
        "AMP": amp,
        "Average qtdiff": avg_diff,
        "Rational bubble pval": pval,
        "Number of timesteps used to test rationality": len_rise,
        "SPEC": is_rational,
    }
    metric_run_list.append(metrics)


################### START CONCATENATING #########################################

df_final = pd.DataFrame(metric_run_list)
df_final.set_index(["Model", "Temp", "Mem", "Risk", "Steps", "NAgents", "Prompt", "Repeat", "Context Depth"], inplace=True)
df_final.dropna(how="all", inplace=True)

#dfi.export(df_final, base_path / "analysis/tables/experiment_analysis.png")
#df_final.to_csv(base_path / "analysis/stats/experiment_analysis.csv")

group_levels = ["Model", "Temp", "Mem", "Risk", "Steps", "NAgents", "Prompt", "Context Depth"]

# Define aggregations: average for most numeric columns, sum if needed
agg_dict = {
        "Rpts": "sum",

        "RAD": "mean",
        "GAD": "mean",
        "RD": "mean",
        "GD": "mean",
        "RDMAX": "mean",
        "Std pr": "mean",
        "IQR pr": "mean",
        "Vol": "mean",

        "Returns irrational iid": "mean",
        "Returns irrational HAC": "mean",
        "BIAS": "mean",
        "Agents inefficient": "mean",

        "$P_{bubble}$": "mean",
        "$P_{bubble}^{mean}$": "mean",

        "Time of first peak": "mean",
        "$T_{bottom \\rightarrow peak}$": "mean",
        "HALF": "mean",
        "AMP": "mean",
        "Average qtdiff": "mean",
        "Rational bubble pval": "mean",
        "Number of timesteps used to test rationality": "mean",
        "SPEC": "mean",
    }

# Aggregate
df_summary = df_final.groupby(level=group_levels).agg(agg_dict)


# Optional: round numeric columns for display
df_summary = df_summary.round(2)

# Reset index if you want a flat dataframe
#print(df_summary.columns)

########### CHANGE ACCORDING TO THE ANALYSIS #####################


# columns_to_drop = ['$P_{bubble}$', '$P_{bubble}^{mean}$',
#         'Time of first peak',
#        '$T_{bottom \\rightarrow peak}$', 'HALF',
#        'AMP', 'Average qtdiff', 'Rational bubble pval',
#        'Number of timesteps used to test rationality', 'SPEC',
#        'RAD', 'GAD', 'GD', 'IQR pr']

# # columns_to_drop = ['RAD', 'GAD', 'RD', 'GD', 'RDMAX', 'Std pr',
# #       'IQR pr']

#df_summary.drop(columns=columns_to_drop, inplace=True)

########### CHANGE ACCORDING TO THE ANALYSIS #####################

df_summary.sort_values(by = "RD", ascending=False, inplace=True)



dfi.export(df_summary, base_path / "analysis/tables/experiment_summary.png")
#df_summary.to_csv(base_path / "analysis/stats/experiment_summary_master.csv")

df_summary.reset_index(inplace=True)
df_summary["Model"] = df_summary["Model"].replace(name_map)
df_summary.set_index(["Model"], inplace=True)

########## FOR INITIAL RESULTS #######################
#latex_output = df_summary.to_latex(float_format="%.2f", columns = ['Rpts', 'RD', 'RDMAX', 'Std pr', "IQR pr"])

########### FOR BUBBLE ANALYSIS ONLY ######################
# latex_output = df_summary.to_latex(float_format="%.2f", columns = ["Rpts", '$P_{bubble}$', '$P_{bubble}^{mean}$',
#        '$T_{bottom \\rightarrow peak}$', 'HALF',
#        'AMP',
#        'SPEC'])

############ FOR MIXED ANALYSIS ######################

latex_output = df_summary.to_latex(float_format="%.2f", columns = ["Temp", "Mem", "Rpts", "RD", "RDMAX", "IQR pr", '$P_{bubble}$',
       '$T_{bottom \\rightarrow peak}$', 'HALF',
       'SPEC', "BIAS"], na_rep="-")

# Define your desired order in a list
ordered_cols = [
    "Temp", "Mem", "Rpts", "RD", "RDMAX", "IQR pr",'$P_{bubble}$', 'SPEC', "BIAS"
]

# ordered_cols = [
#     "Rpts", "RD", "RAD", "GD", "GAD", "RDMAX", "IQR pr", "Std pr"]

# ordered_cols = ['$P_{bubble}$', "$P_{bubble}^{mean}$",
#     '$T_{bottom \\rightarrow peak}$', 'HALF', 'SPEC', "BIAS"
# ]

# Reorder the dataframe and then convert
latex_output = df_summary[ordered_cols].to_latex(
    float_format="%.2f", 
    na_rep="-",
    escape=False  # Crucial for rendering your LaTeX column headers correctly
)

#latex_output = df_summary.to_latex(float_format="%.2f", columns = ["Rpts", "RD", "GD", "RAD", "GAD", "RDMAX", "Std pr", "IQR pr"])

print(latex_output)
