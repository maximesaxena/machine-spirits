import pandas as pd
import numpy as np
import pickle
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from bubble_utils import *
from json_repair import repair_json
from google import genai
from google.genai import types
import google.api_core.exceptions
import time

prompt_nonlinear = """
Analyse the following response from an agent trying to predict the price of an asset in a market experiment. Identify if the agent is clearly and explicitly using non-linear extrapolation to make their prediction, and explain your reasoning.  Some examples of non-linear reasoning are:

- Uses a quadratic or higher order polynomial
- Uses an exponential model
- Reasons about the returns of the price, or percentage change in price, rather than about absolute price changes
- Reasons about the rate of change of the differences in prices.

Your response should be in exclusively in JSON format, with the structure below:

{{"reasoning": "your reasoning here", "Non-linear extrapolation": 1 if non-linear extrapolation is used, 0 otherwise}}

Here is the text to analyse:

{}
"""

prompt_fundamental = """
Analyse the following response from an agent trying to predict the price of an asset in a market experiment. Identify if the agent is clearly and explicitly anchoring their prediction around what they consider is a fundamental asset price.  This fundamental price can be calculated in any way, such as dividend discounting or any other method. For reference, the correct fundamental price in this experiment is 60 but the agent could be anchoring to a different, incorrect, fundamental value.

Your response should be in exclusively in JSON format, with the structure below:

{{"reasoning": "your reasoning here", "Fundamental": 1 if fundamental price is used, 0 otherwise}}

Here is the text to analyse:

{}
"""
    
def generate_gemma(model_name, message):
        """
        Adapts the chat history to Gemini and GEMMA-SPECIFIC format and calls the API.
        """
        # Extract system prompt if present (Gemini handles this separately)
        system_instruction = None
        gemini_history = []
        gemini_history.append({"role": "user", "parts": [{"text": message}]})

        try:
            client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
            config = types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=10000)

            response = client.models.generate_content(
                model=model_name,
                config=config,
                contents=gemini_history)
            
            #time.sleep(3)
            return response.text
        
        except google.api_core.exceptions.ResourceExhausted as e:
            print(f"Gemini API Rate Limit Exceeded: {e}. Sleeping for 60 seconds.")
            time.sleep(60)
            return ""
            
        except Exception as e:
            print(f"Gemini API Error: {e}")
            time.sleep(60)
            return ""
    
def analyse_text(model, text, prompt, classifier_type):
    """
    Docstring for analyse_text
    
    :param text: Description
    """

    full_prompt = prompt.format(text)
    response = generate_gemma(model, full_prompt)
    print(response)
    start = response.find('{')
    end = response.rfind('}')
    classification_dict = repair_json(response[start:end + 1], return_objects=True)
    return classification_dict[classifier_type] , classification_dict["reasoning"]


base_path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked"
data_path = base_path + r"\analysis\stats\reasoning_traces\master_traces_mixed_markets.jsonl"

print(f"Loading data from {data_path}...")
df = pd.read_json(data_path, lines=True)

print(f"Loaded {len(df)} rows. Starting classification...")

# 2. Iterate and Update
for i in df.index:
    
    modified = False

    if pd.isna(df.loc[i, "Fundamental classification"]):
        text = df.loc[i, "Agent reasoning"]
        print(f"Row {i}: Classifying Fundamental...")
        
        try:
            val, reason = analyse_text("gemma-3-27b-it", text, prompt_fundamental, "Fundamental")
            if val is not None:
                df.loc[i, "Fundamental classification"] = val
                df.loc[i, "Fundamental classification reasoning"] = reason
                modified = True
        except Exception as e:
            print(f"Error on row {i} (Fundamental): {e}")

    # --- NON-LINEAR CLASSIFICATION ---
    if pd.isna(df.loc[i, "Non-linear classification"]):
        text = df.loc[i, "Agent reasoning"]
        print(f"Row {i}: Classifying Non-linear...")
        
        try:
            val, reason = analyse_text("gemma-3-27b-it", text, prompt_nonlinear, "Non-linear extrapolation")
            if val is not None:
                df.loc[i, "Non-linear classification"] = val
                df.loc[i, "Non-linear classification reasoning"] = reason
                modified = True
        except Exception as e:
            print(f"Error on row {i} (Non-linear): {e}")

    
    if (i % 20 == 0 and modified) or i == len(df) - 1:
        df.to_json(data_path, orient='records', lines=True)
        print(f"--> Saved progress at row {i}")

print("Processing complete. Final save.")
df.to_json(data_path, orient='records', lines=True)