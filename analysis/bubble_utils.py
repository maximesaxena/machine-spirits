# Bubble detection and market quality metrics: Stöckl (RAD/RD/RDMAX), Powell (GAD/GD), and binary classifiers.
import pandas as pd
import numpy as np
import pickle
from scipy import stats
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
import statsmodels.api as sm

################# STANDARD BUBBLE METRICS ##########################

def stockl_metrics(actual_prices: pd.Series, fundamental: float):
    """
    Compute Stöckl bubble metrics (RAD, RD)

    prices: pandas Series of prices 
    fundamental: scalar fundamental value
    """
    rel_dev = (actual_prices - fundamental) / fundamental

    RAD = rel_dev.abs().mean()
    RD = rel_dev.mean()

    return RAD, RD

def RDMAX(actual_prices: pd.Series, fundamental: float):
    """
    Compute Stöckl RDMAX metric

    prices: pandas Series of prices 
    fundamental: scalar fundamental value
    """
    rel_dev = (actual_prices - fundamental) / fundamental
    RDMAX = rel_dev.max()
    return RDMAX

def powell_metrics(actual_prices: pd.Series, fundamental: float):
    """
    Compute Powell bubble metrics (GAD, GD)

    prices: pandas Series of prices 
    fundamental: scalar fundamental value
    """
    GAD = (np.exp(np.mean(np.abs(np.log(actual_prices / fundamental))))) - 1 
    GD = (np.exp(np.mean(np.log(actual_prices / fundamental)))) - 1
    return GAD, GD

def variation_metrics(actual_prices: pd.Series):
    """
    Compute variation metrics: Standard Deviation and Interquartile Range of prices

    prices: pandas Series of prices 
    """
    std_price = actual_prices.std()
    iqr_price = actual_prices.quantile(0.75) - actual_prices.quantile(0.25)
    return std_price, iqr_price

############### BINARY BUBBLE FUNCS ##########################

def is_bubble(actual_prices: pd.Series, threshold: float = 300, persist_steps: int = 3):
    """
    Returns a simple bool for if there is a bubble in the run as defined
    by prices exceeding threshold for persist_steps consecutive steps.
    
    :param actual_prices: pd series with realised market prices in 
    """
    above_prices = actual_prices > threshold

    is_high = above_prices.any()
    consec = np.convolve(above_prices.astype(int),
                     np.ones(persist_steps, dtype=int),
                     mode="valid")
    is_persistant = (consec >= persist_steps).any()


    return is_high and is_persistant

def is_bubble_mean(actual_prices: pd.Series, fundamental: float = 60):
    """
    Calculate if bubble according to the mean price being twice the fundamental price.
    
    :param actual_prices: pd series with realised market prices in
    :param fundamental: fundamental value
    """
    return actual_prices.mean() >= 2 * fundamental

def is_bubble_rolling(actual_prices: pd.Series, window: int = 5):
    """
    Calculate if bubble according to the price being 2s.d above the trailing average
    :param actual_prices: pd series with realised market prices in
    
    """

    
    actual_price_rolling_avg = actual_prices.rolling(window=window).mean()
    actual_price_rolling_std = actual_prices.rolling(window=window).std()
    bubble_cond = actual_prices > (actual_price_rolling_avg + 2 * actual_price_rolling_std)
    return int(bubble_cond.any())

def count_bubbles(actual_prices: pd.Series, threshold: float = 500):
    """
    Counts the number of bubbles and returns an int
    
    :param actual_prices: pd series with realised market prices in
    """
    in_bub = actual_prices>threshold
    return (in_bub.astype(int).diff()==1).sum()


################ ANALYSIS OF FIRST BUBBLE ###########################

def analyze_first_bubble(actual_prices: pd.Series, fair_value: float = 60, threshold: float = 300):
    """
    Analyzes the first bubble in the actual prices series and returns key metrics.
    
    :param actual_prices: pd series with realised market prices in
    :param fundamental: fundamental value
    :returns: tuple containing (bubble amplitude, max price, time of first peak, 
               timesteps to first peak, half-life of first peak)
    """
    high_price = actual_prices > threshold
    is_local_max = actual_prices == actual_prices.rolling(window=7, center=True).max()

    peaks = actual_prices[high_price & is_local_max]
    firt_peak_idx = peaks.index[0] if not peaks.empty else np.nan
    first_peak = peaks.iloc[0] if not peaks.empty else np.nan
    amplitude = (first_peak - fair_value) / fair_value if not np.isnan(first_peak) else np.nan

    cut_actual_prices = actual_prices[:firt_peak_idx] if not np.isnan(firt_peak_idx) else actual_prices
    below_fv = cut_actual_prices <= fair_value

    start_idx = 0
    ramp_up_time = np.nan


    if not np.isnan(firt_peak_idx):
        if len(cut_actual_prices[below_fv])==0:
            start_idx = 0
        else:
            last_below_fv_idx = cut_actual_prices[below_fv].index[-1]
            start_idx = last_below_fv_idx + 1
        ramp_up_time = firt_peak_idx - start_idx
    
    half_life = np.nan
    if not np.isnan(firt_peak_idx):
        half_price = first_peak / 2
        post_peak_prices = actual_prices[firt_peak_idx:]
        below_half_price = post_peak_prices <= half_price
        if below_half_price.any():
            half_life_idx = post_peak_prices[below_half_price].index[0]
            half_life = half_life_idx - firt_peak_idx

    return start_idx, firt_peak_idx, amplitude, ramp_up_time, half_life



def rationality(actual_prices: pd.Series, start_idx: int, peak_idx: int):
    """
    Takes in the prices saved from running the llm experiment, as well as the previously calculated start and end of first bubble and returns the average qt+1 - qt.
    See Car Hommes bubbles paper for more details on derivation. 
    
    :param df: dataframe saved after running the llm experiments
    :returns: average difference in qt during the upwards movement of the bubble formation, t-value and p-value from one-sided t-test
    
    """

    #check that a bubble actually forms
    if not is_bubble(actual_prices, threshold=300, persist_steps=5):
        return np.nan, np.nan, np.nan

    first_bubble_prices = actual_prices[start_idx:peak_idx+1]

    slow_down = first_bubble_prices - first_bubble_prices.shift(1) <= first_bubble_prices.shift(1) - first_bubble_prices.shift(2)
    if slow_down.any():
        last_index = slow_down.idxmax()
    else:
        last_index = int(first_bubble_prices.index[-1])

    valid_prices = first_bubble_prices[:last_index]
    #print(valid_prices)

    #compute the series qt
    qt = valid_prices.apply(lambda x: np.log(x-60))
    #print(qt)

    #compute the difference in qts
    qdiff = qt - qt.shift(1)
    #print(qdiff)

    #compute the average difference
    avg_diff = qdiff.mean()
    #print(avg_diff)

    if len(qdiff.dropna())<2:
        return avg_diff, 1, len(valid_prices)
    else:
        test_results = stats.ttest_1samp(qdiff, popmean=np.log(1.05), alternative='greater', nan_policy="omit")


    return avg_diff, test_results.pvalue, len(valid_prices)

def create_re_prices(constant):
    t = np.arange(1,51)
    data = 60 + (constant * ((1.05)**t))
    series = pd.Series(data, name="re_prices")
    flag = series > 1000
    series[flag] = 60
    return series


def test_excess_returns(prices: pd.Series, r: float = 0.05, y_bar: float = 3.0, alpha: float = 0.05) -> tuple:
    """
    Tests if the excess returns of a price series are statistically different from zero.
    
    Parameters:
    -----------
    prices : pd.Series
        A time-series of asset prices.
    r : float
        The risk-free interest rate (default 0.05).
    y_bar : float
        The average dividend paid by the asset (default 3.0).
    alpha : float
        The significance level for the hypothesis test (default 0.05).
        
    Returns:
    --------
    tuple of bool
        (reject_iid, reject_hac) 
        True if the null hypothesis (mean = 0) is REJECTED.
        False if the null hypothesis is NOT REJECTED.
    """
    # Extract raw numpy array to avoid pandas index alignment issues 
    p_vals = prices.values
    
    # Calculate the gross risk-free rate
    R = 1 + r
    
    # Calculate Excess Returns (R_tilde)
    excess_returns = p_vals[1:] + y_bar - (R * p_vals[:-1])
    
    # Regress the excess returns on a constant
    X = np.ones(len(excess_returns))
    Y = excess_returns
    model = sm.OLS(Y, X)
    
    # 1. Test Assuming No Autocorrelation (i.i.d.)
    results_iid = model.fit()
    p_value_iid = results_iid.pvalues[0]
    reject_iid = bool(p_value_iid < alpha)
    
    # 2. Test Accounting for 1 Lag Autocorrelation (HAC 1)
    results_hac = model.fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    p_value_hac = results_hac.pvalues[0]
    reject_hac = bool(p_value_hac < alpha)
    
    return (reject_iid, reject_hac)


def test_unbiasedness(actual_prices: pd.Series, predicted_prices: pd.Series, alpha: float = 0.05) -> bool:
    """
    Tests for forecast unbiasedness using the Keane and Runkle (1990) specification.
    Regression: Actual_Price = a0 + a1 * Expected_Price + error
    Null Hypothesis (Rationality): a0 = 0 AND a1 = 1
    
    Returns True if H0 is REJECTED (evidence of bias/irrationality).
    """
    df = pd.DataFrame({
        'actual': actual_prices,
        'predicted': predicted_prices
    }).dropna()
    
    # EXTRACTION: Get raw numpy arrays to completely bypass the patsy parser
    Y = df['actual'].values
    
    # prepend=True explicitly places the constant at column 0, and predicted at column 1
    X = sm.add_constant(df['predicted'].values, prepend=True)
    
    model = sm.OLS(Y, X)
    results = model.fit(cov_type='HAC', cov_kwds={'maxlags': None, 'use_correction': True})
    
    # Math: param[0] (const) = 0, param[1] (predicted) = 1
    R = np.array([[1, 0], 
                  [0, 1]])
    q = np.array([0, 1])
    
    # scalar=True prevents the FutureWarning from appearing
    wald_test = results.wald_test((R, q), scalar=True)
    
    return bool(wald_test.pvalue < alpha)


def test_efficiency(actual_prices: pd.Series, predicted_prices: pd.Series, observations: pd.Series, alpha: float = 0.05) -> bool:
    """
    Tests for forecast efficiency by including a known observation (like a past forecast error).
    Regression: Actual_Price = a0 + a1 * Expected_Price + a2 * Observation + error
    Null Hypothesis (Rationality): a0 = 0, a1 = 1, AND a2 = 0
    
    Returns True if H0 is REJECTED (evidence of inefficiency/irrationality).
    """
    df = pd.DataFrame({
        'actual': actual_prices,
        'predicted': predicted_prices,
        'obs': observations
    }).dropna()
    
    # EXTRACTION: Get raw numpy arrays to completely bypass the patsy parser
    Y = df['actual'].values
    
    # prepend=True: const at column 0, predicted at column 1, obs at column 2
    X = sm.add_constant(df[['predicted', 'obs']].values, prepend=True)
    
    model = sm.OLS(Y, X)
    results = model.fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    
    # Math: param[0] = 0 (const), param[1] = 1 (predicted), param[2] = 0 (obs)
    R = np.array([[1, 0, 0], 
                  [0, 1, 0], 
                  [0, 0, 1]])
    q = np.array([0, 1, 0])
    
    wald_test = results.wald_test((R, q), scalar=True)
    
    return bool(wald_test.pvalue < alpha)

from scipy.stats import spearmanr

def calculate_roughness(prices):
    """
    Analyzes a price series by sorting indices from highest to lowest price.
    Calculates Spearman Rank Correlation and Roughness of the resulting index list.
    
    Parameters:
    prices (list or np.array): A sequence of 50 price values.
    
    Returns:
    tuple: (spearman_correlation, roughness_measure)
    """
    # Ensure input is a numpy array
    prices = np.array(prices)
    
    # 1. Extract the list of indices sorted by price descending
    # (Highest price index comes first, lowest price index comes last)
    sorted_indices = np.argsort(prices)[::-1]
    
    # 2. Calculate Spearman Rank Correlation
    # This compares the list of indices against a perfectly ordered sequence [0, 1, 2... 49]
    # A value near 1 or -1 indicates a single strong trend (one side of a peak).
    # A value near 0 indicates the 'muddled' state where highs and lows are scattered.
    ranks = np.arange(len(sorted_indices))
    corr, _ = spearmanr(ranks, sorted_indices)
    
    # 3. Calculate Roughness Measure
    # The average absolute distance between adjacent elements in our sorted index list.
    # Low roughness = High prices occur near each other in time (one bump).
    # High roughness = High prices are scattered across the timeline (multiple peaks).
    diffs = np.abs(np.diff(sorted_indices))
    roughness = np.mean(diffs)
    
    return (corr, roughness)

def calculate_volatility(price_series, periods=1):
    """
    Calculates the annualized volatility of a price series.
    
    Parameters:
    price_series (pd.Series): Series of asset prices.
    periods (int): Number of trading periods in a year (default 252 for daily stocks).
    
    Returns:
    float: The annualized volatility (as a decimal).
    """
    # 1. Calculate daily log returns
    # Log returns are preferred for time-series additivity
    log_returns = np.log(price_series / price_series.shift(1))
    
    # 2. Calculate the standard deviation of returns
    daily_std = log_returns.std()
    
    # 3. Annualize the volatility
    # Volatility scales with the square root of time
    annualized_vol = daily_std * np.sqrt(periods)
    
    return annualized_vol
