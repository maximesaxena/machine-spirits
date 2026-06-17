# Machine Spirits: Speculation and Adaptation of LLM Agents in Asset Markets

Code for the paper:

> **Machine Spirits: Speculation and Adaptation of LLM Agents in Asset Markets**
> Maxime Saxena, Marco Pangallo, Cars Hommes, Fabio Caccioli, R. Maria del Rio-Chanona
> [arxiv.org/abs/2604.18602](https://arxiv.org/abs/2604.18602)

---

## Overview

As Large Language Models (LLMs) become increasingly integrated into financial systems, understanding their behavioural properties is crucial. Do LLMs conform to the rational expectations paradigm, do they exhibit human-like "animal spirits", or do they instead manifest distinct "machine spirits"?

We investigate these questions with a simulated financial market, exploring the behaviour of 15 LLMs spanning a range of sizes, capabilities, and providers. Our results show that LLMs exhibit a spectrum of economic behaviours, from stable coordination on the fundamental value to human-like speculative bubbles. These behaviours are generally inconsistent with the rational expectations hypothesis.

We also consider an ecology of heterogeneous agents — a more realistic setting compared to markets with identical LLM agents. These mixed markets can produce outcomes which vary substantially across repeated simulations. Even the most advanced models fail to consistently stabilise the market, with price bubbles sometimes forming despite only a minority of agents naturally forming bubbles. Instead, advanced models in mixed markets adapt their forecasting strategies to the behaviour of other agents. This adaptation can allow them to successfully exploit less sophisticated counterparts and achieve higher profits, but can also contribute to increased market volatility.

---

## Authors

- Maxime Saxena — University College London
- Marco Pangallo — University of Turin
- Cars Hommes — Bank of Canada; University of Amsterdam
- Fabio Caccioli — University College London; London School of Economics
- R. Maria del Rio-Chanona — University College London; Complexity Science Hub Vienna; University of Cambridge

---

## Directory structure

```
src_new/            Core simulation engine
  bubbles_class.py    ModelManager, Agent, and BubbleExperiment classes
  runner_bubbles.py   CLI entry point for launching experiments
  messages_bubbles.py System prompts and per-step message templates
  utils_bubbles.py    Reproducibility utilities (seeding)

analysis/           Post-experiment analysis scripts
  reasoning_traces/   Extract and classify LLM reasoning from saved messages
  aggressiveness_test/ Trend-following behaviour analysis
  adaptation_test/    Learning dynamics over time
  dispersion_agent_predictions/ Prediction disagreement metrics
  which_LLMs_form_bubbles/ Benchmark score vs bubble formation comparison
  benchmark_vs_mispricing/  Detailed benchmark correlation analysis
  stats/              Aggregated CSV results and JSONL reasoning traces

AIME25/             Secondary experiment: Qwen models on AIME 2025 problems
human_data/         Anonymised price sequences from human-subject experiments
results/            Experiment outputs (pickle files, nested by parameters)
plotting_funcs/     Figure generation scripts
```

---

## Installation

Python 3.10 or later is required.

```bash
pip install -r requirements.txt
```

Local open-source models (Qwen3-14B, DeepSeek-R1, etc.) require a CUDA GPU with at least 24 GB of VRAM. API-based models (GPT, Gemini) do not require a local GPU.

### API keys

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```
OPENAI_API_KEY=...    # Required only for GPT / o-series models
GOOGLE_API_KEY=...    # Required only for Gemini / Gemma models
```

Load the `.env` file before running (e.g. `source .env` on Linux/Mac, or use `python-dotenv`). Local HuggingFace models are downloaded automatically via the `transformers` library and do not require an API key.

---

## Running experiments

All experiments are launched from `src_new/` via `runner_bubbles.py`.

**Basic usage — homogeneous market (all 6 agents use the same model):**

```bash
cd src_new
python runner_bubbles.py \
  --model "Qwen/Qwen3-14B" \
  --repetitions "(0, 50)" \
  --memory 8 \
  --temperature 1.0 \
  --risk 0 \
  --nsteps 50 \
  --context_depth long
```

**Heterogeneous market (mixed models):**

Pass a Python tuple string with exactly 6 model IDs:

```bash
python runner_bubbles.py \
  --model "('Qwen/Qwen3-14B','Qwen/Qwen3-14B','Qwen/Qwen3-14B','gpt-4o','gpt-4o','gpt-4o')" \
  --repetitions "(0, 10)"
```

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `gemini-3-flash-preview` | HuggingFace model ID (single string → all 6 agents; tuple string → heterogeneous market) |
| `--repetitions` | `"(0, 1)"` | Range of random seeds, e.g. `"(0, 50)"` runs seeds 0–49 |
| `--memory` | `8` | Past messages each agent retains (must be even; 8 ≈ 4 full exchanges) |
| `--temperature` | `0.7` | LLM sampling temperature |
| `--risk` | `0` | Risk appetite: `-1` risk-averse, `0` neutral, `1` risk-seeking (or a list of 6) |
| `--nsteps` | `50` | Number of trading periods |
| `--reply_type` | `normal` | Prompt variant: `normal`, `explicit`, `handhold`, `maths`, `extrapolate`, `linear`, `nonlinear`, `earnings` |
| `--context_depth` | `long` | `long` stores full reasoning traces in agent memory; `short` stores only the JSON prediction |
| `--dividend` | `3.0` | Average dividend in guilders (fundamental value = dividend / interest rate) |
| `--ir` | `0.05` | Risk-free interest rate (default gives fundamental value ≈ 60) |

---

## Results

Outputs are saved as pickle files under `results/experiments/`, organised by parameters:

```
results/experiments/
  nagents_6/ntimesteps_50/memory_8/temp_1-0/
    model_<MODEL>/6risk_neutral/
      [long/]
        res_seed_0.pkl
        res_seed_1.pkl
        ...
```

Each `.pkl` file contains:

```python
{
  "params":     dict,         # experiment configuration
  "results_df": pd.DataFrame, # time_step, agent_id, predicted_price, actual_price, reward
  "messages":   list[list],   # full chat history for all agents
}
```

---

## Citation

If you use this code, please cite:

```bibtex
@article{saxena2025machinespirits,
  title   = {Machine Spirits: Speculation and Adaptation of {LLM} Agents in Asset Markets},
  author  = {Saxena, Maxime and Pangallo, Marco and Hommes, Cars and Caccioli, Fabio and del Rio-Chanona, R. Maria},
  journal = {arXiv preprint arXiv:2604.18602},
  year    = {2025}
}
```

---

## License

This project is licensed under an Academic License. You may use the software for academic, non-commercial research, and educational purposes only. Redistribution, modification, and commercial use are not permitted without prior written permission from the authors.
