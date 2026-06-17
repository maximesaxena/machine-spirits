# Core simulation classes: ModelManager (LLM routing), Agent (single forecaster), and BubbleExperiment (market runner).
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import re
import pickle
import gc
import os
import time
from json_repair import repair_json
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils_bubbles import *
from messages_bubbles import *
from google import genai
from google.genai import types
from openai import OpenAI    
import google.api_core.exceptions
from collections import Counter

# ===============================================================
# Model Manager
# Handles switching between Local GPU, Gemini API and OpenAI API
# ===============================================================
class ModelManager:
    def __init__(self, device: str, seed:int, client):
        self.device = device
        self.current_model_name: Optional[str] = None
        self.model = None
        self.tokenizer = None
        self.client = client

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

        if model_name.endswith("_no_reasoning"):
            model_name = model_name[:-13]

        if self.current_model_name == model_name:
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
                 temperature: float, 
                 seed: int) -> str:
        
        # Ensure context is prepared
        self.load_model(model_name)
        seed_everything(seed)

        # Route to appropriate handler
        if self._is_gemini(model_name):
            return self._generate_gemini(model_name, messages, temperature)
        elif self._is_gemma(model_name):
            return self._generate_gemma(model_name, messages, temperature)
        elif self._is_openai(model_name):
            return self._generate_openai(model_name, messages, temperature, seed)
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
                max_output_tokens=30000)

            response = client.models.generate_content(
                model=model_name,
                config=config,
                contents=gemini_history)
            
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
                temperature=temperature, max_output_tokens=30000)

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
            time.sleep(60)
            print(f"Gemini API Error: {e}")
            return ""

    # -----------------------------------------------------------
    # Handler: OpenAI API
    # -----------------------------------------------------------

    def _generate_openai(self, model_name: str, messages: List[Dict[str, str]], temperature: float, seed: int) -> str:

        if model_name == "gpt-5-mini":
            temperature = 1.0
        
        chat_completion = self.client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            seed=seed)
        
        
        return chat_completion.choices[0].message.content


    # -----------------------------------------------------------
    # Handler: Local GPU
    # -----------------------------------------------------------
    def _generate_hf(self, model_name: str,messages: List[Dict[str, str]], temperature: float) -> str:
        

        if model_name == "nvidia/Llama-3.1-Nemotron-Nano-8B-v1":
            messages[0]["content"] = messages[0]["content"] + "\n detailed thinking on"

        if model_name == "nvidia/Llama-3.1-Nemotron-Nano-8B-v1_no_reasoning":
            messages[0]["content"] = messages[0]["content"] + "\n detailed thinking off"
            messages.append({"role":"assistant", "content":"<think>\n</think>"})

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
                    temperature=temperature,
                    do_sample=True,
                    max_new_tokens=30000,
                    top_k=0,
                    top_p=1.0,
                    pad_token_id=self.tokenizer.pad_token_id)
            except:
                gc.collect()
                torch.cuda.empty_cache()
                output = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    temperature=temperature,
                    do_sample=True,
                    max_new_tokens=30000,
                    top_k=0,
                    top_p=1.0,
                    pad_token_id=self.tokenizer.pad_token_id,
                    cache_implementation="offloaded")

        new_tokens = output[0][input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ===============================================================
# Agent Class (calls LLM via ModelManager)
# ===============================================================
@dataclass
class Agent:
    agent_id: int
    model_name: str
    risk_appetite: float
    temperature: float
    memory: int
    nsteps: int
    messages: List[Dict[str, str]] = field(init=False)
    context_depth: str

    def __post_init__(self):
        """
        Runs automatically after __init__.
        Modifies the system prompt based on risk appetite.
        """
        # We append to the existing content string rather than adding a new message object.
        # This ensures we maintain a single "System Prompt" which is safer for Gemini/Llama.

        self.messages = [
        {"role": "system", "content": background_messages_original_bubbles.format(self.nsteps+1, self.nsteps+1)}]
        
        if self.risk_appetite == -1:
            # Assuming 'risk_averse_message' is imported from messages_bubbles
            self.messages[0]["content"] += f"\n\n{risk_averse_message_bubbles}"
            
        elif self.risk_appetite == 1:
            # Assuming 'risk_seeking_message' is imported from messages_bubbles
            self.messages[0]["content"] += f"\n\n{risk_seeking_message_bubbles}"

    def parse_json_reply(self, reply: str, timestep: int) -> Tuple[Any, bool, str]:
        """Parse JSON reply from LLM output using json-repair for maximum robustness."""
        # 1. Basic sanity check
        if not reply or not isinstance(reply, str):
            return "", False, "empty"

        # 2. Extract the JSON sandwich (handles preamble/postamble)
        start = reply.find('{')
        end = reply.rfind('}')
        
        if start == -1 or end == -1 or start >= end:
            return "", False, "json"
        
        json_str = reply[start:end + 1]

        # 3. Use json_repair to fix and parse the content
        try:
            # repair_json can return a dict directly if return_objects=True
            reply_dict = repair_json(json_str, return_objects=True)
            
            # If repair fails to produce a dictionary (e.g., returns a string or None)
            if not isinstance(reply_dict, dict):
                return "", False, "json"
                
        except Exception:
            return "", False, "json"

        # 4. Validation
        ok = self._check_json_keys(reply_dict, timestep)
        if not ok: 
            return "", False, "keys"
        
        ok = self._is_below_1000(reply_dict, timestep)
        if not ok: 
            return "", False, "value"

        return reply_dict, True, "no error"

    @staticmethod
    def _check_json_keys(obj: Dict[str, Any], t: int) -> bool:
        if t == 0:
            return all(k in obj for k in ["predictedValue1", "predictedValue2"])
        return "predictedValue" in obj
    
    @staticmethod
    def _is_below_1000(obj: Dict[str, Any], t: int) -> bool:
        if t==0:
            return all(float(obj[k]) <= 1000 for k in ["predictedValue1", "predictedValue2"])
        return (float(obj["predictedValue"]) <= 1000 and float(obj["predictedValue"]) >= 0)

    def predict(self,
                timestep: int,
                new_message: str,
                seed_llm: int,
                instructions_len: int,
                model_manager: ModelManager) -> Tuple[Any, bool]:
        
        attempts = 0
        
        
        if self.memory == 0:
            remembered = self.messages[:instructions_len]
        else:
            if timestep == 0:
                remembered = self.messages[:instructions_len]
            else:
                mem = min(self.memory, len(self.messages) - instructions_len)
                remembered = self.messages[:instructions_len] + self.messages[-mem:]

        # Add current user message
        self.messages.append({"role": "user", "content": new_message})
        remembered.append({"role": "user", "content": new_message})
        
        print(f"ID {self.agent_id} @ time {timestep} USER: {new_message}")

        while attempts < 6:
            try:
                
                

                reply = model_manager.generate(
                    model_name=self.model_name,
                    messages=remembered,
                    temperature=self.temperature,
                    seed=seed_llm
                )
                
                print(f"ID {self.agent_id} @ time {timestep} ASSISTANT: {reply}")

                rep, ok, err = self.parse_json_reply(reply, timestep)

                if ok:
                    if self.context_depth == "long":
                        self.messages.append({"role": "assistant", "content": reply})
                    else:
                        self.messages.append({"role": "assistant", "content": str(rep)})
                    return rep, True

                # Retry logic
                attempts += 1
                seed_llm += 1
                
                if err in ("json", "keys", "empty"):
                    if self.context_depth == "long":
                        remembered.append({"role": "assistant", "content": reply})
                    else:
                        remembered.append({"role": "assistant", "content": str(rep)})
                    remembered.append({"role": "user", "content": new_message_json})
                    print(f"ID {self.agent_id} @ time {timestep} RETRYING due to {err} error. Attempt {attempts}/5.")
                    continue

                if err == "value":
                    if self.context_depth == "short":
                        remembered.append({"role": "assistant", "content": rep})
                    else:
                        remembered.append({"role": "assistant", "content": reply})
                    remembered.append({"role": "user", "content": message_exceed_1000})
                    self.messages[0]["content"] = self.messages[0]["content"] + "\n Price limits: All predicted prices must be between 0 and 1000."
                    print(f"ID {self.agent_id} @ time {timestep} RETRYING due to {err} error. Attempt {attempts}/5.")
                    continue
            
            except Exception as e:
                print(f"Prediction error: {e}")
                return None, False

        return None, False


# ===============================================================
# Bubble Experiment Class
# ===============================================================
class BubbleExperiment:
    def __init__(self,
                 model_names: List[str],
                 risk_appetites: List[float],
                 noise_mean: float = 3.0,
                 noise_sd: float = 0,
                 temperature: float = 1.0,
                 memory: int = 0,
                 seed: int = 0,
                 nsteps: int = 50,
                 device: Optional[str] = None,
                 reply_type: str="normal",
                 context_depth: str="long"):

        assert len(model_names) == len(risk_appetites)
        
        if device is None:
            if torch.cuda.is_available(): device = "cuda"
            elif hasattr(torch, "mps") and torch.mps.is_available(): device = "mps"
            else: device = "cpu"

        self.device = device
        self.noise_mean = noise_mean
        self.noise_sd = noise_sd
        self.temperature = temperature
        self.memory = memory
        self.risk_appetites = risk_appetites
        self.model_names = model_names
        self.seed = seed
        self.nsteps = nsteps
        self.reply_type = reply_type
        self.context_depth = context_depth

        self.agents: List[Agent] = []
        for i, (mname, risk) in enumerate(zip(model_names, risk_appetites)):
            agent = Agent(
                agent_id=i,
                model_name=mname,
                risk_appetite=risk,
                temperature=temperature,
                memory=memory,
                nsteps=int(self.nsteps),
                context_depth=context_depth)
            self.agents.append(agent)
        
        client=None
        if any("gpt" in m for m in model_names) or any(m in ["o1", "o3", "o1-mini", "o3-mini", "o4-mini"] for m in model_names):
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

        self.model_manager = ModelManager(device=self.device, seed=int(seed), client=client)

    @staticmethod
    def earnings(pe: np.ndarray, p: float) -> np.ndarray:
        return np.maximum(1300 - ((1300 / 49) * ((p - pe) ** 2)), 0)

    @staticmethod
    def f_bubbles(preds: np.ndarray, noise_mean: float, noise_sd: float, r: float = 0.05) -> float:
        y = np.random.normal(noise_mean, noise_sd)
        R = 1 + r
        return (np.mean(preds) + y) / R

    def run(self, path_exp: str = "../results/experiments/"):
        seed_everything(self.seed)
        n_steps = self.nsteps
        n_agents = len(self.agents)
        p_array = np.full(n_steps, np.nan)
        pe_agents = np.full((n_agents, n_steps + 1), np.nan)
        rewards = np.full((n_agents, n_steps), np.nan)
        seeds = np.random.randint(0, 1_000_000, size=(n_agents, n_steps))
        instructions_len = 1

        for t in range(n_steps):
            predictions = np.full(n_agents, np.nan)
            predictionsprior = np.full(n_agents, np.nan)
            for a_idx, agent in enumerate(self.agents):
                seed_llm = int(seeds[a_idx, t])

                if t == 0:
                    user_msg = initial_message_bubbles
                else:
                    total_reward = np.sum(rewards[a_idx, :t])
                    last_reward = rewards[a_idx, t-1]
                    last_error = pe_agents[a_idx,t-1] - p_array[t-1]
                    if last_error > 0: error_str = "high"
                    else: error_str = "low"
                    last_price = p_array[t-1]
                    last_prediction = pe_agents[a_idx, t]

                    table_header = (
                    """| Time Step | Market Price | Your Prediction | \n
                        | :---: | :---: | :---: |""")
                
                    # Generate the Markdown table rows
                    table_rows = []
                    for step in range(t+1):
                        
                        # Ensure values are available (not NaN) before formatting
                        p_val = round(p_array[step], 2) if not np.isnan(p_array[step]) else 'N/A'
                        pe_val = round(pe_agents[a_idx,step], 2) if not np.isnan(pe_agents[a_idx,step]) else 'N/A'
                        
                        # Format as a Markdown table row
                        table_rows.append(f"| {step+1} | {p_val} | {pe_val} |")
                    
                    # Combine rows into the final table string
                    historical_data_table = table_header + '\n' + '\n'.join(table_rows)

                    if self.reply_type == "explicit":
                        user_msg = follow_up_message_explicit.format(
                            t + 1, historical_data_table, t, total_reward, last_price, t, abs(last_error),error_str, last_reward,
                             last_prediction, t+1, t, t+1, t + 2
                        )
                    elif self.reply_type == "handhold":
                        user_msg = follow_up_message_handhold.format(
                            t + 1, historical_data_table, t, total_reward, last_price, t, abs(last_error),error_str, last_reward,
                             last_prediction, t+1, t, t+1, t + 2
                        )
                    elif self.reply_type == "earnings":
                        user_msg = follow_up_message_earnings.format(
                            t + 1, historical_data_table, t, total_reward, last_reward, t + 2
                        )
                    elif self.reply_type == "maths":
                        user_msg = follow_up_message_maths.format(
                            t + 1, historical_data_table, t, total_reward, last_reward, t + 2
                        )
                    elif self.reply_type == "extrapolate":
                        user_msg = follow_up_message_extrapolate.format(
                            t + 1, historical_data_table, t, total_reward, last_reward, t + 2
                        )
                    elif self.reply_type == "linear":
                        user_msg = follow_up_message_linear.format(
                            t + 1, historical_data_table, t, total_reward, last_reward, t + 2
                        )
                    elif self.reply_type == "nonlinear":
                        user_msg = follow_up_message_nonlinear.format(
                            t + 1, historical_data_table, t, total_reward, last_reward, t + 2
                        )
                    else:
                        user_msg = follow_up_message.format(
                            t + 1, historical_data_table, t, total_reward, last_reward, t + 2
                        )

                rep, ok = agent.predict(
                    timestep=t,
                    new_message=user_msg,
                    seed_llm=seed_llm,
                    instructions_len=instructions_len,
                    model_manager=self.model_manager, 
                )

                if not ok:
                    print(f"Agent {a_idx} failed at step {t}.")
                    return p_array, pe_agents, rewards, [ag.messages for ag in self.agents]

                if t == 0:
                    pe_agents[a_idx, 0] = float(rep["predictedValue1"])
                    pe_agents[a_idx, 1] = float(rep["predictedValue2"])
                    predictions[a_idx] = pe_agents[a_idx, 1]
                    predictionsprior[a_idx] = pe_agents[a_idx,0]
                else:
                    pe_agents[a_idx, t + 1] = float(rep["predictedValue"])
                    predictions[a_idx] = pe_agents[a_idx, t+1]
                    predictionsprior[a_idx] = pe_agents[a_idx, t]

            p_t = round(self.f_bubbles(preds=predictions, noise_mean=self.noise_mean, noise_sd=self.noise_sd), 2)
            p_array[t] = p_t
            rewards[:, t] = np.round(self.earnings(predictionsprior, p_t), 2)

            if n_steps != 50:
                df = self._build_results_df(p_array, pe_agents, rewards)
                self._save_results(df, path_exp)

        if np.count_nonzero(~np.isnan(p_array)) >= 5:
            df = self._build_results_df(p_array, pe_agents, rewards)
            self._save_results(df, path_exp)

        return p_array, pe_agents, rewards, [ag.messages for ag in self.agents]

    def _build_results_df(self, p_array: np.ndarray, pe_agents: np.ndarray, rewards: np.ndarray) -> pd.DataFrame:
        n_agents, steps_plus = pe_agents.shape
        n_steps = steps_plus - 1
        rows = []
        for t in range(n_steps):
            for a in range(n_agents):
                rows.append({
                    "time_step": t,
                    "agent_id": a,
                    "predicted_price": pe_agents[a, t],
                    "actual_price": p_array[t],
                    "reward": rewards[a, t],
                })
        return pd.DataFrame(rows)

    def _save_results(self, df: pd.DataFrame, path_exp: str):


        def slugify(s: str) -> str:
            return re.sub(r'\W+', '-', s)

        def canonical_model_string(model_names):
            counts = Counter(model_names)
            parts = []
            for model, count in sorted(counts.items(), key=lambda x: slugify(x[0])):
                parts.append(f"{count}{slugify(model)}")
            return "_and_".join(parts)

        def canonical_risk_string(risk_appetites):
            risk_names = {-1: "risk_averse", 0: "risk_neutral", 1: "risk_seeking"}
            counts = Counter(risk_appetites)

            parts = []
            for r in sorted(counts):  # numeric ordering: -1, 0, 1
                parts.append(f"{counts[r]}{risk_names[r]}")

            return "_and_".join(parts)

        # ---------- canonical identifiers ----------

        llm_str = canonical_model_string(self.model_names)
        risk_str = canonical_risk_string(self.risk_appetites)
        temp_str = str(float(self.temperature)).replace(".", "-")

        # ---------- output path ----------

        path_parts = [
            path_exp,
            f"nagents_{len(self.agents)}",
            f"ntimesteps_{self.nsteps}",
            f"memory_{self.memory}",
            f"temp_{temp_str}",
            f"model_{llm_str}",
            f"{risk_str}",
        ]

        think_model_list = ["Qwen/Qwen3-14B", "allenai/Olmo-3-7B-Think", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "mistralai/Ministral-3-14B-Reasoning-2512"
                            , "nvidia/Llama-3.1-Nemotron-Nano-8B-v1", "Qwen/Qwen3-32B"]
        has_common = not set(self.model_names).isdisjoint(think_model_list)

        if self.context_depth == "long" and has_common:
            path_parts.append("long")

        path_out = os.path.join(*path_parts)
        os.makedirs(path_out, exist_ok=True)

        # ---------- parameters ----------

        params = {
            "model_names": self.model_names,
            "risk_appetites": self.risk_appetites,
            "noise_mean": self.noise_mean,
            "noise_sd": self.noise_sd,
            "temperature": self.temperature,
            "memory": self.memory,
            "seed": self.seed,
            "nsteps": self.nsteps,
            "context_depth": self.context_depth,
        }

        messages_list = [agent.messages for agent in self.agents]

        # ---------- save ----------

        suffix = "_" + self.reply_type if not self.reply_type in ["normal"] else ""
        filename = f"res_seed_{self.seed}{suffix}.pkl"

        with open(os.path.join(path_out, filename), "wb") as f:
            pickle.dump(
                {
                    "params": params,
                    "results_df": df,
                    "messages": messages_list,
                },
                f,
            )
