import pandas as pd
import numpy as np
import pickle


def average_earnings(df: pd.DataFrame):
    """
    Computes the min, average and max total earnings across participants for an experiment run
    
    :param df: dataframe containing all the price predictions and earnings
    """
    df_new = df.set_index(["time_step", "agent_id"])
    df_new = df_new.groupby("agent_id").sum()["reward"]
    
    return df_new.min(), df_new.mean(), df_new.max()

def std_earnings(df: pd.DataFrame):
    """
    Returns the std of earnings across all agents and timesteps
    
    :param df: dataframe containing all the price predictions and earnings
    """
    rewards = df["reward"]

    return rewards.std()

def agent_earnings_std(df:pd.DataFrame):
    """
    Computes the std of earnings for each participant and returns min, max and avg
    of those std. 
    
    :param df: usual dataframe of all price preds and earnings
    """
    df_new = df.set_index(["time_step", "agent_id"])
    df_new = df_new.groupby("agent_id").std()["reward"]
    return df_new.min(), df_new.mean(), df_new.max()









if __name__=="__main__":
    path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\old\old_results\experiments\nagents_6\ntimesteps_50\memory_0\temp_0-3\model_meta-llama-Llama-3-1-8B-Instruct\risk_neutral\res_seed_1.pkl"
    with open(path, "rb") as f:
        res = pickle.load(f)
    df = res["results_df"]

    print(agent_earnings_std(df))