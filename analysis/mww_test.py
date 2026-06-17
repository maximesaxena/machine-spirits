# Mann–Whitney U test comparing bubble metrics across models; outputs a LaTeX p-value table.
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


def mann_whitney_model_comparison(
    df_final,
    model_a,
    model_b,
    metrics,
    index_level,
    correction="holm"
):
    """
    One-sided Mann–Whitney U tests for model_a > model_b
    on per-run experimental metrics.

    Parameters
    ----------
    df_final : pd.DataFrame
        Per-run metrics with a MultiIndex that includes `index_level`.
    model_a : str
        Model hypothesised to have larger values.
    model_b : str
        Baseline model.
    metrics : list[str]
        Metrics to test.
    index_level :
        Name of the MultiIndex level containing model names.
    correction : str
        Multiple-testing correction (e.g. 'holm', 'bonferroni', 'fdr_bh').

    Returns
    -------
    pd.DataFrame
        Test results sorted by p-value.
    """
    metric= None
    if metrics is None:
        metrics = [
            "RAD", "GAD", "RD", "GD",
            "RDMAX", "Std price", "IQR price"
        ]

    results = []

    for metric in metrics:
        try:
            x = (
                df_final
                .xs(model_a, level=index_level)[metric]
                .dropna()
                .values
            )

            y = (
                df_final
                .xs(model_b, level=index_level)[metric]
                .dropna()
                .values
            )
        except KeyError:
            continue

        if len(x) == 0 or len(y) == 0:
            continue

        u_stat, p_val = mannwhitneyu(
            x, y,
            alternative="greater",
            method="auto"
        )

        results.append({
            "Metric": metric,
            "U statistic": u_stat,
            "p-value": p_val,
            "Median " + str(model_a): np.median(x),
            "Median " + str(model_b): np.median(y),
            "N " + str(model_a): len(x),
            "N " + str(model_b): len(y),
        })

    if not results:
        return pd.DataFrame()

    res_df = pd.DataFrame(results)
    res_df["p_adj"] = multipletests(
        res_df["p-value"],
        method=correction
    )[1]

    return res_df.reset_index(drop=True)

def pivot_mw_pvalues(mw_results):
    """
    Pivot Mann–Whitney results so metrics are columns
    and only p and p_adj values are shown.

    Parameters
    ----------
    mw_results : pd.DataFrame
        Output of mann_whitney_model_comparison().
    decimals : int
        Decimal rounding for display.

    Returns
    -------
    pd.DataFrame
        Wide-format table with metrics as columns.
    """

    pvals = (
        mw_results
        .set_index("Metric")[["p-value", "p_adj"]]
        .T
    )

    pvals.index = ["p", "p_adj"]

    return pvals


path = Path(__file__).resolve().parents[1] / "analysis/stats/experiment_analysis_master.csv"
with open(path, "r") as f:
    df_final = pd.read_csv(f, index_col=[0,1,2,3,4,5,6], header=0)

#df_final = df_final.xs("Qwen/Qwen3-14B_no_reasoning", level="Model", drop_level=False)

mwu_results = mann_whitney_model_comparison(
    df_final, model_a=("Qwen/Qwen3-14B","normal"), model_b=("Qwen/Qwen3-14B_no_reasoning","nonlinear"), metrics = None, index_level= ["Model","Prompt"]
)

print(mwu_results)
pval_table = pivot_mw_pvalues(mwu_results)

print(pval_table.to_latex(float_format="%.2e",caption="Under construction", label="tab:mww_qwenpvals"))