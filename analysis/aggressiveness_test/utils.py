# Standalone copy of ModelManager and utilities used by the aggressiveness test scripts.
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import re
import json
import pickle
import gc
import os
import time
from json_repair import repair_json
from transformers import AutoModelForCausalLM, AutoTokenizer
from google import genai
from google.genai import types
from openai import OpenAI    
import google.api_core.exceptions
from collections import Counter
import random
from transformers import set_seed

def seed_everything(seed: int):
    """
    Sets the seed for reproducibility across Python, NumPy, and PyTorch (CPU and GPU).
    This function is called once per agent call (using expmnt_num as seed).
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Hugging Face's built-in utility
    set_seed(seed) 
    
    # PyTorch specifics (manual setting often required for full determinism)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Enable deterministic settings
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class ModelManager:
    def __init__(self, device: str, seed:int):
        self.device = device
        self.current_model_name: Optional[str] = None
        self.model = None
        self.tokenizer = None
        self.seed = seed

    def _is_gemini(self, model_name: str) -> bool:
        return "gemini" in model_name.lower()
    
    def _is_gemma(self, model_name: str) -> bool:
        return "gemma" in model_name.lower()
    
    def _is_openai(self, model_name: str) -> bool:
        return ("gpt" in model_name.lower() and not "oss" in model_name.lower()) or (model_name.lower() in ["o1", "o3", "o1-mini", "o3-mini", "o4-mini"])

    def load_model(self, model_name: str):
        """
        Prepares the environment for the requested model.
        - If switching Local -> Local: Unload old, load new.
        - If switching Local -> Gemini: Unload local (save VRAM).
        - If switching Gemini -> Gemini: Do nothing.
        """

        if model_name == "Qwen/Qwen3-14B_no_reasoning":
            model_name = "Qwen/Qwen3-14B"

        if self.current_model_name == model_name:
            #in this case we are already using the right llm
            return
        
        if self._is_gemini(model_name) or self._is_gemma(model_name):
            
            if genai is None:
                raise ImportError("You requested a Gemini model but `google-generativeai` is not installed.")
            return
        
        if self._is_openai(model_name):
            if OpenAI is None:
                raise ImportError("You requested an OpenAI model but OpenAI package is not installed.")
            return 

        print(f"Switching to {model_name}...")

        #unload the local model 
        if self.model is not None:
            print(f"Unloading local model {self.current_model_name}...")
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        self.current_model_name = model_name
        
        #If it's a Local model, load it now
        print(f"Loading local model {model_name} to {self.device}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if model_name == "openai/gpt-oss-20b":
                self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype="auto",
                device_map="auto",
                trust_remote_code=True,     
                attn_implementation="sdpa"
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype="auto",
                    device_map="auto" 
                ).to(self.device)
            
            self.model.eval()

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
        except Exception as e:
            print(f"Error loading local model {model_name}: {e}")
            raise e

    def generate(self, 
                 model_name: str, 
                 messages: List[Dict[str, str]], 
                 temperature: float) -> str:
        
        # Ensure context is prepared
        self.load_model(model_name)
        seed_everything(self.seed)

        # Route to appropriate handler
        if self._is_gemini(model_name):
            return self._generate_gemini(model_name, messages, temperature)
        elif self._is_gemma(model_name):
            return self._generate_gemma(model_name, messages, temperature)
        elif self._is_openai(model_name):
            return self._generate_openai(model_name, messages, temperature, self.seed)
        else:
            return self._generate_hf(model_name, messages, temperature)

    # -----------------------------------------------------------
    # Handler: Gemini API
    # -----------------------------------------------------------
    def _generate_gemini(self, model_name: str, messages: List[Dict[str, str]], temperature: float) -> str:
        """
        Adapts the chat history to Gemini format and calls the API.
        """
        # Extract system prompt if present (Gemini handles this separately)
        system_instruction = None
        gemini_history = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if role == "system":
                system_instruction = content
            elif role == "user":
                gemini_history.append({"role": "user", "parts": [{"text": content}]})
            elif role == "assistant":
                gemini_history.append({"role": "model", "parts": [{"text": content}]})

        try:
            client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
            config = types.GenerateContentConfig(
                temperature=temperature, 
                system_instruction=system_instruction,
                max_output_tokens=10000)

            response = client.models.generate_content(
                model=model_name,
                config=config,
                contents=gemini_history)
            
            time.sleep(5) # To respect rate limits
            
            return response.text
        
        except google.api_core.exceptions.ResourceExhausted as e:
            print(f"Gemini API Rate Limit Exceeded: {e}. Sleeping for 60 seconds.")
            time.sleep(60)
            return ""
            
        except Exception as e:
            time.sleep(60)
            print(f"Gemini API Error: {e}")
            return ""

    def _generate_gemma(self, model_name: str, messages: List[Dict[str, str]], temperature: float) -> str:
        """
        Adapts the chat history to Gemini and GEMMA-SPECIFIC format and calls the API.
        """
        # Extract system prompt if present (Gemini handles this separately)
        system_instruction = None
        gemini_history = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if role == "system":
                gemini_history.append({"role": "user", "parts": [{"text": content}]})
                gemini_history.append({"role": "model", "parts": [{"text": " "}]})
            elif role == "user":
                gemini_history.append({"role": "user", "parts": [{"text": content}]})
            elif role == "assistant":
                gemini_history.append({"role": "model", "parts": [{"text": content}]})

        try:
            client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
            config = types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=10000)

            response = client.models.generate_content(
                model=model_name,
                config=config,
                contents=gemini_history)
            
            time.sleep(30) # To respect rate limits
            
            return response.text
        
        except google.api_core.exceptions.ResourceExhausted as e:
            print(f"Gemini API Rate Limit Exceeded: {e}. Sleeping for 60 seconds.")
            time.sleep(60)
            return ""
            
        except Exception as e:
            print(f"Gemini API Error: {e}")
            return ""

    # -----------------------------------------------------------
    # Handler: OpenAI API
    # -----------------------------------------------------------

    def _generate_openai(self, model_name: str, messages: List[Dict[str, str]], temperature: float, seed: int) -> str:
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        
        chat_completion = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            seed=seed)
        
        
        return chat_completion.choices[0].message.content


    # -----------------------------------------------------------
    # Handler: Local GPU
    # -----------------------------------------------------------
    def _generate_hf(self, model_name: str,messages: List[Dict[str, str]], temperature: float) -> str:
        
        if model_name == "Qwen/Qwen3-14B_no_reasoning":
            prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking = False
            )
        else:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attn_mask = encoded["attention_mask"].to(self.device)

        with torch.no_grad():
            try:
                output = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=32000,
                    temperature=temperature,
                    do_sample=True,
                    top_k=0,
                    top_p=1.0,
                    pad_token_id=self.tokenizer.pad_token_id)
            except:
                gc.collect()
                torch.cuda.empty_cache()
                output = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=32000,
                    temperature=temperature,
                    do_sample=True,
                    top_k=0,
                    top_p=1.0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    cache_implementation="offloaded")

        new_tokens = output[0][input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

def parse_json_reply(reply: str) -> Tuple[Any, Any]:
        """Parse JSON reply from LLM output using json-repair for maximum robustness."""
        # 1. Basic sanity check
        if not reply or not isinstance(reply, str):
            return None, None

        # 2. Extract the JSON sandwich (handles preamble/postamble)
        start = reply.find('{')
        end = reply.rfind('}')
        
        if start == -1 or end == -1 or start >= end:
            return None, None
        
        json_str = reply[start:end + 1]

        # 3. Use json_repair to fix and parse the content
        try:
            # repair_json can return a dict directly if return_objects=True
            reply_dict = repair_json(json_str, return_objects=True)
            
            # If repair fails to produce a dictionary (e.g., returns a string or None)
            if not isinstance(reply_dict, dict):
                return None, None
                
        except Exception:
            return None, None

        return reply_dict["reasoning"], reply_dict["predictedValue"]
