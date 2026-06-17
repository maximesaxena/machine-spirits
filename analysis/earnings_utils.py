# Utility functions for computing per-agent earnings statistics from experiment result DataFrames.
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









if __name__ == "__main__":
    # Set path to a results pkl file to test earnings functions.
    raise NotImplementedError("Set 'path' to a results pkl before running this module directly.")