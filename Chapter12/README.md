# Building a portfolio simulator with news signals and RL

Code for the capstone chapter of *Applied Reinforcement Learning* (Manning).

This is a **teaching system**, not an investment product. It shows how to *engineer*
a reinforcement-learning system that works end to end — the environment, the state
representation, the reward, the agent, and an honest evaluation — and how to wire a
fine-tuned language model into that system as a **state encoder**. Nothing here is a
profit claim, and none of it is investment advice.

---

## The idea in one picture

An RL agent manages a small ETF portfolio. A language model reads financial news and
turns it into a **structured numeric market signal** that becomes part of the agent's
state. The LLM never trades — it only describes the market. The RL agent is the only
component that makes portfolio decisions.

```
   financial news + market context
        -> LLM signal extractor            (fine-tuned in Step 4)
        -> structured JSON signal           (the 13-field MarketSignal schema)
        -> RL trading environment state     (Step 1)
        -> RL portfolio decision (PPO)      (Step 2)
        -> portfolio reward + evaluation    (Steps 5-6)
```

The chapter's whole argument is about **representation quality**: keep the algorithm
fixed, change only the quality of the news signal, and watch what happens to
performance. That is why the news block of the state can be switched on or off (and
swapped between naive / base-LLM / fine-tuned-LLM signals) without touching anything
else.

---

## The files (each is one "Step" from the chapter)

| File | Step | What it does |
|---|---|---|
| `ch12_trading_env.py`         | 1   | The modular portfolio trading environment: action templates, the `MarketSignal` schema, the state builder, the shaped reward, and a seeded synthetic market. No external data needed. |
| `rl_w_o_llm_training.py`      | 2   | Trains the PPO portfolio agent with the news block **off** (price/portfolio features only). The first rung of the comparison ladder and a clean RL-only baseline. |
| `build_signal_dataset.py`     | 3   | Builds and validates the news→signal fine-tuning dataset. Staged, resumable pipeline: `collect → snapshot → curate → naive → label → clean → build → stats`. The `label` stage calls the DeepSeek "oracle." |
| `finetune_signal_extractor.py`| 4   | Fine-tunes a small instruct LLM (LoRA + SFT, loss masked to the JSON tokens) to emit valid signal JSON, then evaluates base-vs-fine-tuned on the held-out test set. |
| `rl_llm_integration.py`       | 5-6 | Wires the signal extractor into the environment and runs the six-portfolio comparison (buy-and-hold SPY, equal weight, and four PPO agents). Also contains the signal-driven market generator. |

Import graph (so you know what depends on what):

```
ch12_trading_env.py
      ^                         build_signal_dataset.py
      |                                 ^
rl_w_o_llm_training.py                  |
      ^                         finetune_signal_extractor.py
      |                                 ^
      +------------ rl_llm_integration.py ------------+
```

Keep all files in the same directory so the cross-imports resolve.

---

## Prerequisites and installation

Familiarity with portfolio returns, PPO and LoRA. The environment demo and the two self-tests run on a CPU with synthetic inputs. For full student training and signal generation, use CUDA-enabled PyTorch, space for base weights and a matching signal dataset and adapter. Keep the five Python scripts together for their local imports.

NumPy and PyTorch run the market and policies, Matplotlib draws results, and Transformers, tqdm and Jinja2 support the signal model and tokenizer. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.12.10. Start in `Chapter12/` and run these commands in a macOS or Linux shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Choose the inputs for your run

| What you want to run | What to have ready |
|---|---|
| Environment, self-tests or price-only PPO | Installed chapter requirements. The scripts generate the market locally. |
| Collect fresh news and label it | Internet access. Install `datasets` for the Hugging Face sources and `openai` and `httpx` for the teacher client. Set `DEEPSEEK_API_KEY` in your environment before the paid `label` stage. |
| Train the student | `train.jsonl` and `test.jsonl` in the dataset directory. The driver downloads Qwen2.5-1.5B-Instruct on first use, or accepts a local path via `--model_name`. |
| Generate the signal cache | Dated `clean.jsonl`, matching `naive_labels.jsonl`, the same base model and the Step 4 `lora_adapter.pt` in its adapter directory. |
| Train from an existing cache | Keep the matching `market_and_signals.npz` and `timeline_meta.json` together in the integration output directory. The `train` stage reads both. |

Install the optional collection and labeling libraries only if you intend to run those stages.

```bash
python -m pip install datasets openai httpx
```

## How to run

Every script takes `--help`. The examples below use each script's defaults. The exact
hyperparameters used in the chapter are in the book text.

### Step 1 — sanity-check the environment
```bash
python ch12_trading_env.py --use_news
python build_signal_dataset.py selftest --data_dir runs/signal-selftest
python finetune_signal_extractor.py --selftest
```

### Step 2 — train the RL-only agent (no LLM)
```bash
python rl_w_o_llm_training.py --output_dir ./outputs_rl_no_llm
```
Trains PPO on the earlier part of the price history and evaluates on the later, unseen
part (chronological split, no look-ahead). Writes metrics and plots to `--output_dir`.

### Step 3 — build the fine-tuning dataset
To create new teacher labels, try the pilot first. The full command can make many billable API requests.
```bash
python build_signal_dataset.py all --data_dir ./signal_dataset --pilot 20   # cheap pilot first
python build_signal_dataset.py all --data_dir ./signal_dataset              # full run
```
Or run one stage at a time (each writes a file the next stage reads, so you can inspect
and resume):
```bash
python build_signal_dataset.py collect  --data_dir ./signal_dataset
python build_signal_dataset.py snapshot  --data_dir ./signal_dataset
python build_signal_dataset.py curate    --data_dir ./signal_dataset
python build_signal_dataset.py naive     --data_dir ./signal_dataset
python build_signal_dataset.py label     --data_dir ./signal_dataset --pilot 20
python build_signal_dataset.py clean     --data_dir ./signal_dataset
python build_signal_dataset.py build     --data_dir ./signal_dataset
python build_signal_dataset.py stats     --data_dir ./signal_dataset
```
(`selftest` runs offline logic checks and needs no network or key.)

### Step 4 — fine-tune the signal extractor (LoRA + SFT)
```bash
python finetune_signal_extractor.py \
  --data_dir ./signal_dataset \
  --output_dir ./signal_llm_lora
```
Trains the LoRA adapters and prints a base-vs-fine-tuned report (JSON validity, per-signal
MAE, directional accuracy). Use `--skip_train` to reload a saved adapter and only
evaluate, or `--selftest` for offline checks.

### Steps 5–6 — compare six portfolios
```bash
python rl_llm_integration.py all \
  --data_dir ./signal_dataset \
  --signal_llm_dir ./signal_llm_lora \
  --output_dir ./outputs_integration
```
`signals` generates each mode's signals over the price history; `train` trains and
evaluates the agents; `all` does both. The final report compares the six portfolios on
Sharpe, annualized return/volatility, max drawdown, and turnover.

---

## Outputs

Each script writes to its `--output_dir` / `--data_dir`: JSON metrics, per-mode results,
and matplotlib figures. Start with `final_report.json` for the six portfolios and `eval_curves.npz` for equity and allocation curves. The simulator uses teacher signals to help generate returns. Read these results as a test of the signal in that constructed market.

## Reproducibility & honesty notes

- **Seeded** synthetic market and training, so runs are repeatable.
- **Chronological** train/test split and **no look-ahead** by construction — the state at
  day *t* uses only data up to *t*.
- The market in Steps 5–6 is **signal-driven by design**: the oracle (DeepSeek) signal
  genuinely drives next-day returns, so the experiment cleanly measures *how much oracle
  signal survives distillation into the small model, and how much trading value that
  buys*. On real, near-efficient markets you should not expect these magnitudes — the
  point is the engineering method, not the numbers.

## License / attribution

Companion code for *Applied Reinforcement Learning* (Manning), Chapter 12. Educational
use. Not investment advice.
