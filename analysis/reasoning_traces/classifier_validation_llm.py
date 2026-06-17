import sys
import os
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
import numpy as np
import pickle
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
            return ""
    
def analyse_text(model, text, prompt, purpose):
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
    if purpose == "nonlinear":
        return classification_dict["Non-linear extrapolation"] , classification_dict["reasoning"]
    else:
        return classification_dict["Fundamental"] , classification_dict["reasoning"]


path = r"C:\Users\mgbsa\Desktop\UCL PhD\gpt_agents_forked\analysis\stats\reasoning_traces\llm_classification_validation.csv"
df = pd.read_csv(path, index_col="Numbered")

print(df.head)

for index, row in df.iterrows():
    if pd.isna(row['Nonlinear LLM classification']) or pd.isna(row['Fundamental LLM classification']):
        text = row["Agent reasoning"]
        try:
            classification = analyse_text("gemma-3-27b-it", text, prompt_nonlinear, "nonlinear")
            df.at[index, 'Nonlinear LLM classification'] = classification[0]
        except:
            print("Whoops!")
            continue
        try:
            classification = analyse_text("gemma-3-27b-it", text, prompt_fundamental, "fundamental")
            df.at[index, 'Fundamental LLM classification'] = classification[0]
        except:
            print("Whoops!")
            continue
        print("df saved")
        df.to_csv(path, index_label="Numbered")
    else:
        print("Already done")
