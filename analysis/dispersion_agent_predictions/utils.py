# Utility functions decomposing forecast errors into common error and dispersion error components.
import numpy as np
import pandas as pd


def dispersion_analysis(df, tmax):
    """
    Breaks down the predictions for an experiment into average dispersion error and average common error
    
    :param df: results_df from the experiment
    """
    df = df[df["time_step"]<tmax]

    ############## First calc the average individual error ##############

    individual_errors = []
    for index, row in df.iterrows():
        individual_errors.append(((row["predicted_price"]) - row["actual_price"])**2)
    avg_individual_error = np.mean(individual_errors)

    ############## Then calc the average common error ##############

    mean_errors = []
    for t in range(max(df["time_step"])+1):
        time_step_df = df[df["time_step"] == t]
        mean_predicted_price = time_step_df["predicted_price"].mean()
        mean_error = (mean_predicted_price - time_step_df["actual_price"].iloc[0])**2
        mean_errors.append(mean_error)
    avg_common_error = np.mean(mean_errors)

    ############## Finally, calculate the average dispersion error ##############

    avg_dispersion_error = avg_individual_error - avg_common_error

    return avg_individual_error, avg_dispersion_error, avg_common_error


def dispersion_analysis_humans(df, tmax):
    """
    Breaks down the predictions for an experiment into average dispersion error and average common error
    
    :param df: results_df from the experiment
    """

    df = df.iloc[:tmax,:]

    ############## First calc the average individual error ##############

    individual_errors = []
    for index, row in df.iterrows():
        for col in range(1,7):
            individual_errors.append(((df.iloc[index,col]) - df.iloc[index, 0])**2)
    avg_individual_error = np.mean(individual_errors)

    ############## Then calc the average common error ##############

    mean_errors = []
    for index, row in df.iterrows():
        
        mean_predicted_price = row.iloc[1:].mean()
        mean_error = (mean_predicted_price - row.iloc[0])**2
        mean_errors.append(mean_error)
    avg_common_error = np.mean(mean_errors)

    ############## Finally, calculate the average dispersion error ##############

    avg_dispersion_error = avg_individual_error - avg_common_error

    return avg_individual_error, avg_dispersion_error, avg_common_error


if __name__ == "__main__":
    import pickle
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "results/experiments/nagents_6/ntimesteps_50/memory_4/temp_1-0/model_6Qwen-Qwen3-14B/6risk_neutral/res_seed_0.pkl"
    with open(path, "rb") as f:
        data = pickle.load(f)
    df = data["results_df"]
    result = dispersion_analysis(df)
    print(result)