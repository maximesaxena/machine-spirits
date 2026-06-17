# Computes classification reports and Cohen's kappa between human and LLM (Gemma) classifiers.
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score, cohen_kappa_score


path = Path(__file__).resolve().parents[2] / "analysis/stats/reasoning_traces/llm_classification_validation.csv"

df = pd.read_csv(path, index_col="Numbered")

df_human_nonlinear = df["Nonlinear classification"]
df_llm_nonlinear = df["Nonlinear LLM classification"]

df_human_fund = df["Fundamental classification"]
df_llm_fund = df["Fundamental LLM classification"]

print("================ NONLINEAR ANALYSIS =====================")

report = classification_report(df_human_nonlinear, df_llm_nonlinear)
report_dict = classification_report(df_human_nonlinear, df_llm_nonlinear, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
latex_code = report_df.to_latex(index=True, float_format="%.2f", caption="Classification report for non-linear detection (LLM vs human labels).", label="app:llmvalidnonlinear")

print(cohen_kappa_score(df_human_nonlinear, df_llm_nonlinear))


print("================ FUNDAMENTAL ANALYSIS =====================")

report = classification_report(df_human_fund, df_llm_fund)
report_dict = classification_report(df_human_fund, df_llm_fund, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
latex_code = report_df.to_latex(index=True, float_format="%.2f", caption="Classification report for fundamental strategy detection (LLM vs human labels).", label="app:llmvalidfund")
print(cohen_kappa_score(df_human_fund, df_llm_fund))