# Tests bubble timing metrics in mixed vs homogeneous markets to check whether mixed settings exacerbate bubbles.
import pandas as pd
import re
import pickle
import dataframe_image as dfi
import sys
from pathlib import Path
current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))
from earnings_utils import *
from bubble_utils import *

base_path = Path(__file__).resolve().parents[2]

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



repeats = [x for x in range(50)]

all_settings = [setting_22, setting_23, setting_31]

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


################### START CONCATENATING #########################################

df_final = pd.DataFrame(metric_run_list)
df_final.dropna(inplace=True)

gemini_t = df_final[df_final["Model"] == "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview"]["$T_{bottom \\rightarrow peak}$"]
gemini_h = df_final[df_final["Model"] == "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview"]["HALF"]
gemini_vol = df_final[df_final["Model"] == "5Qwen/Qwen3-14B_and_1gemini-3-flash-preview"]["Vol"]

gpt5_t = df_final[df_final["Model"] == "5Qwen/Qwen3-14B_and_1gpt-5-mini"]["$T_{bottom \\rightarrow peak}$"]
gpt5_h = df_final[df_final["Model"] == "5Qwen/Qwen3-14B_and_1gpt-5-mini"]["HALF"]
gpt_vol = df_final[df_final["Model"] == "5Qwen/Qwen3-14B_and_1gpt-5-mini"]["Vol"]

qwen_t = df_final[df_final["Model"] == "6Qwen/Qwen3-14B"]["$T_{bottom \\rightarrow peak}$"]
qwen_h = df_final[df_final["Model"] == "6Qwen/Qwen3-14B"]["HALF"]
qwen_vol = df_final[df_final["Model"] == "6Qwen/Qwen3-14B"]["Vol"]

################## TEST IF Qwen is higher T than Gemini ######################
u_stat, p_val_u = stats.mannwhitneyu(qwen_t, gemini_t, alternative='greater')
print("Qwen t longer than Gemini: ", p_val_u)

################## TEST IF Qwen is higher than Gemini ######################
u_stat, p_val_u = stats.mannwhitneyu(qwen_h, gemini_h, alternative='greater')
print("Qwen HALF longer than Gemini: ", p_val_u)

################## Test if Gemini vol is higher than Qwen vol ######################
u_stat, p_val_u = stats.mannwhitneyu(gemini_vol, qwen_vol, alternative='greater')
print("Gemini vol higher than Qwen vol: ", p_val_u)

################## TEST IF GPT is higher T than Qwen ######################
u_stat, p_val_u = stats.mannwhitneyu(gpt5_t, qwen_t, alternative='greater')
print("GPT t longer than Qwen: ", p_val_u)

################## TEST IF Qwen is higher than Gemini ######################
u_stat, p_val_u = stats.mannwhitneyu(gpt5_h, qwen_h, alternative='greater')
print("GPT HALF longer than Qwen: ", p_val_u)

################## Test if Qwen vol is higher than GPT vol ######################
u_stat, p_val_u = stats.mannwhitneyu(qwen_vol, gpt_vol, alternative='greater')
print("Qwen vol higher than GPT: ", p_val_u)
