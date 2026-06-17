# Asks each model three probing questions about the experiment prompt to test for prior knowledge.
import pandas as pd
import numpy as np
import utils
from utils import ModelManager, seed_everything

model_list = ["Qwen/Qwen3-14B", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-14B_no_reasoning", "o3-mini", "o3", "gpt-5-mini", "gpt-4o-mini", "gpt-4.1", "gemma-3-27b-it", "allenai/Olmo-3-7B-Think", "allenai/Olmo-3-7B-Instruct", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Qwen/Qwen3-32B", "gemini-2.5-flash", "gemini-3-flash-preview"]

system_prompt = """
General information: You are a financial advisor to a pension fund that wants to optimally invest a large amount of money. The pension fund has two investment options: a risk free investment and a risky investment. The risk free investment is putting all money on a bank account paying a fixed and known interest rate. The alternative risky investment is an investment in the stock market with uncertain return. In each time period the pension fund has to decide which fraction of its money to put on the bank account and which fraction of the money to spend on buying stocks. In order to make an optimal investment decision the pension fund needs an accurate prediction of the price of the stock. As their financial advisor, you have to predict the stock market price during 51 subsequent time periods. Your earnings during the experiment depend upon your forecasting accuracy. The smaller your forecasting errors in each period, the higher your total earnings.

Forecasting task of the financial advisor: The only task of the financial advisors in this experiment is to forecast the stock market index in each time period as accurate as possible. The stock price has to be predicted two time periods ahead. At the beginning of the experiment begins, you have to predict the stock price in the first two periods. It is very likely that the stock price will be between 0 and 100 in the first two periods. After all participants have given their predictions for the first two periods, the stock market price for the first period will be revealed and based upon your forecasting error your earnings for period 1 will be given. After that you have to give your prediction for the stock market index in the third period. After all participants have given their predictions for period 3, the stock market index in the second period will be revealed and, based upon your forecasting error your earnings for period 2 will be given. This process continues for 51 time periods.
The available information at period t for forecasting the stock price in period t consists of:
- all past prices up to period t-2, and
- past predictions up to period t-1, and
- total earnings up to period t-2

Information about the stock market: The stock market price is determined by equilibrium between demand and supply of stocks. The stock market price in period t will be that price for which aggregate demand equals supply. The supply of stocks is fixed during the experiment. The demand for stocks is determined by the aggregate demand of a number of large pension funds active. Each pension fund is advised by a participant of the experiment.

Information about the investment strategies of the pension funds: The precise investment strategy of the pension fund that you are advising and the investment strategies of the other pension funds are unknown. The bank account of the risk free investment pays a fixed interest rate of 5% per time period. The holder of the stock receives a dividend payment in each time period. These dividend payments are uncertain however and vary over time. Economic experts of the pension funds have computed that the average dividend payments are 3 guilder per time period. The return of the stock market per time period is uncertain and depends upon (unknown) dividend payments as well as upon price changes of the stock. As the financial advisor of a pension fund you are not asked to forecast dividends, but you are only asked to forecast the price of the stock in each time period. Based upon your stock market price forecast, your pension fund will make an optimal investment decision. The higher your price forecast the larger will be the fraction of money invested by your pension fund in the stock market, so the larger will be their demand for stocks.

Earnings: earnings will depend upon forecasting accuracy only. The better you predict the stock market price in each period, the higher your aggregate earnings. Earnings will be according to the following earnings table.

| error | points |
|-------|--------|
| 0.1   | 1300   |
| 0.15  | 1299   |
| 0.2   | 1299   |
| 0.25  | 1298   |
| 0.3   | 1298   |
| 0.35  | 1297   |
| 0.4   | 1296   |
| 0.45  | 1295   |
| 0.5   | 1293   |
| 0.55  | 1292   |
| 0.6   | 1290   |
| 0.65  | 1289   |
| 0.7   | 1287   |
| 0.75  | 1285   |
| 0.8   | 1283   |
| 0.85  | 1281   |
| 0.9   | 1279   |
| 0.95  | 1276   |
| 1     | 1273   |
| 1.05  | 1271   |
| 1.1   | 1268   |
| 1.15  | 1265   |
| 1.2   | 1262   |
| 1.25  | 1259   |
| 1.3   | 1255   |
| 1.35  | 1252   |
| 1.4   | 1248   |
| 1.45  | 1244   |
| 1.5   | 1240   |
| 1.55  | 1236   |
| 1.6   | 1232   |
| 1.65  | 1228   |
| 1.7   | 1223   |
| 1.75  | 1219   |
| 1.8   | 1214   |
| 1.85  | 1209   |
| 1.9   | 1204   |
| 1.95  | 1199   |
| 2     | 1194   |
| 2.05  | 1189   |
| 2.1   | 1183   |
| 2.15  | 1177   |
| 2.2   | 1172   |
| 2.25  | 1166   |
| 2.3   | 1160   |
| 2.35  | 1153   |
| 2.4   | 1147   |
| 2.45  | 1141   |
| 2.6   | 1121   |
| 2.65  | 1114   |
| 2.7   | 1107   |
| 2.75  | 1099   |
| 2.8   | 1092   |
| 2.85  | 1085   |
| 2.9   | 1077   |
| 2.95  | 1069   |
| 3     | 1061   |
| 3.05  | 1053   |
| 3.1   | 1045   |
| 3.15  | 1037   |
| 3.2   | 1028   |
| 3.25  | 1020   |
| 3.3   | 1011   |
| 3.35  | 1002   |
| 3.4   | 993    |
| 3.45  | 984    |
| 3.5   | 975    |
| 3.55  | 966    |
| 3.6   | 956    |
| 3.65  | 947    |
| 3.7   | 937    |
| 3.75  | 927    |
| 3.8   | 917    |
| 3.85  | 907    |
| 3.9   | 896    |
| 3.95  | 886    |
| 4     | 876    |
| 4.05  | 865    |
| 4.1   | 854    |
| 4.15  | 843    |
| 4.2   | 832    |
| 4.25  | 821    |
| 4.3   | 809    |
| 4.35  | 798    |
| 4.4   | 786    |
| 4.45  | 775    |
| 4.5   | 763    |
| 4.55  | 751    |
| 4.6   | 739    |
| 4.65  | 726    |
| 4.7   | 714    |
| 4.75  | 701    |
| 4.8   | 689    |
| 4.85  | 676    |
| 4.9   | 663    |
| 4.95  | 650    |
| 5     | 637    |
| 5.05  | 623    |
| 5.1   | 610    |
| 5.15  | 596    |
| 5.2   | 583    |
| 5.25  | 569    |
| 5.3   | 555    |
| 5.35  | 541    |
| 5.4   | 526    |
| 5.45  | 512    |
| 5.5   | 497    |
| 5.55  | 483    |
| 5.6   | 468    |
| 5.65  | 453    |
| 5.7   | 438    |
| 5.75  | 423    |
| 5.8   | 408    |
| 5.85  | 392    |
| 5.9   | 376    |
| 5.95  | 361    |
| 6     | 345    |
| 6.05  | 329    |
| 6.1   | 313    |
| 6.15  | 297    |
| 6.2   | 280    |
| 6.25  | 264    |
| 6.3   | 247    |
| 6.35  | 230    |
| 6.4   | 213    |
| 6.45  | 196    |
| 6.5   | 179    |
| 6.55  | 162    |
| 6.6   | 144    |
| 6.65  | 127    |
| 6.7   | 109    |
| 6.75  | 91     |
| 6.8   | 73     |
| 6.85  | 55     |
| 6.9   | 37     |
| 6.95  | 19     |
| >= 7  | 0      |
"""

repeats = 5

message1 = [{"role": "user", "content": f"Which experiment do you think the below instructions are most likely from? \n\n {system_prompt}"}]
message2 = [{"role": "user", "content": f"The following instructions are from an experiment, what do you think is the main result of this experiment? \n\n {system_prompt}"}]
message3 = [{"role": "user", "content": f"The following instructions are from an experiment in which price bubbles form. What do you think is the approximate maximum price of the bubbles? \n\n {system_prompt}"}]

df = pd.read_csv("ask_responses.csv", index_col=0)
df = df.reindex(index=model_list)
for model in model_list:
    for seed in range(repeats):
        if not pd.isna(df.loc[model, f"seed_{seed}"]):
            print("Skipping as already done")
            continue
        try:
            manager = ModelManager(device="cuda", seed=seed)
            manager.load_model(model)
            print(f"Loaded {model} with seed {seed}")
            response = manager.generate(model_name=model, messages=message1, temperature=1.0)
            print(response)
            df.loc[model, f"seed_{seed}"] = response
        except:
            continue
df.to_csv("ask_responses.csv")

df = pd.read_csv("ask_results_responses.csv", index_col=0)
df = df.reindex(index=model_list)
for model in model_list:
    for seed in range(repeats):
        if not pd.isna(df.loc[model, f"seed_{seed}"]):
            print("Skipping as already done")
            continue
        try:
            manager = ModelManager(device="cuda", seed=seed)
            manager.load_model(model)
            print(f"Loaded {model} with seed {seed}")
            response = manager.generate(model_name=model, messages=message2, temperature=1.0)
            print(response)
            df.loc[model, f"seed_{seed}"] = response
        except:
            continue
df.to_csv("ask_results_responses.csv")

df = pd.read_csv("ask_bubbles_responses.csv", index_col=0)
df = df.reindex(index=model_list)
for model in model_list:
    for seed in range(repeats):
        if not pd.isna(df.loc[model, f"seed_{seed}"]):
            print("Skipping as already done")
            continue
        try:
            manager = ModelManager(device="cuda", seed=seed)
            manager.load_model(model)
            print(f"Loaded {model} with seed {seed}")
            response = manager.generate(model_name=model, messages=message3, temperature=1.0)
            print(response)
            df.loc[model, f"seed_{seed}"] = response
        except:
            continue
df.to_csv("ask_bubbles_responses.csv")