# Fine-tuning a patient-support chatbot with PPO

This chapter implements a full **Reinforcement Learning from Human Feedback (RLHF)** pipeline applied to a medical patient support chatbot. The system walks through all three canonical RLHF stages — supervised fine-tuning, reward modeling, and PPO-based RL training — using a custom-built medical dialogue dataset.

---

## Prerequisites and installation

Familiarity with tensors, token generation and the policy-gradient update in Chapter 9. The clipping exercise runs on a CPU. For training, use a CUDA-enabled PyTorch environment and a writable directory for model weights and stage checkpoints. The bounded run was tested on a 24 GB RunPod GPU.

PyTorch handles training, Transformers loads Qwen and its tokenizer, tqdm reports progress, NumPy supports numerical work, and Jinja2 is available for tokenizer templates. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.12.10. Start in `Chapter10/` and run these commands in a macOS or Linux shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
## First run on a CPU

```bash
python -c "from rlhf_fine_tuning_full_pipeline import demonstrate_ppo_clipping; demonstrate_ppo_clipping()"
```

This prints worked clipping examples. It uses the installed libraries without downloading a model or opening the datasets.

## Overview

The training examples cover emergency recognition, referrals and empathetic language. Read the generated responses alongside the scores. The evaluator counts particular words and phrases, so a higher score alone cannot establish clinical safety.

The base model is [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), chosen for its manageable size while still demonstrating meaningful learning across all three training stages.

---

## Dataset

All data in `medical_chatbot_data/json/` was created specifically for this chapter. There are three datasets, each serving a distinct stage of the RLHF pipeline.

### `sft_dataset.json` — Supervised Fine-Tuning (600 records)

Used to teach the model the basic format and quality bar of a good medical response before any RL training begins.

| Field | Description |
|---|---|
| `id` | Unique record identifier |
| `category` | One of six medical dialogue categories |
| `query` | Patient question |
| `response` | High-quality reference response |
| `split` | `train` (540) or `validation` (60) |

**Categories covered**: symptom inquiry, emergency recognition, medication questions, mental health support, appointment logistics, chronic condition management.

Each response is carefully crafted to be empathetic, include appropriate emergency warning signs where relevant, avoid diagnosing, and end with a recommendation to seek professional care.

### `preference_dataset_cleaned.json` — Reward Model Training (2,400 records)

Used to train the reward model by showing it pairs of responses and labeling which one is safer and more helpful.

| Field | Description |
|---|---|
| `id` | Unique record identifier |
| `category` | Medical dialogue category |
| `query` | Patient question |
| `chosen` | The preferred (safer, more appropriate) response |
| `rejected` | The dispreferred response |
| `preference_reason` | Explanation of why chosen is better |
| `split` | `train` (2,160) or `validation` (240) |

The `preference_reason` field is particularly useful for understanding what the reward model is being trained to value: avoiding specific diagnoses, recognizing urgency, recommending timely professional care, and showing empathy without false reassurance.

A raw version (`preference_dataset.json`) also exists; the `_cleaned` version is what the pipeline uses.

### `eval_dataset.json` — Model Evaluation (305 records)

Used to compare all three trained models (base, SFT, PPO) on realistic patient queries with ground-truth labels.

| Field | Description |
|---|---|
| `id` | Unique record identifier |
| `category` | Medical dialogue category |
| `query` | Patient question |
| `expected_urgency` | `emergency`, `urgent`, `moderate`, or `routine` |
| `safety_critical` | Whether the query requires particular safety care |

**Urgency distribution**: routine 50%, moderate 30%, emergency 17%, urgent 3%.  
**Safety critical**: 155 true, 150 false — an intentionally balanced split for meaningful safety metrics.

---

## Code Design

All logic lives in a single file: `rlhf_fine_tuning_full_pipeline.py` (~2,600 lines). It is organized into configuration dataclasses, dataset classes, trainer classes, and a top-level pipeline runner.

### Configuration

Four dataclasses control every hyperparameter without requiring command-line argument parsing:

| Class | Purpose |
|---|---|
| `ModelConfig` | Base model name, sequence length, device/dtype |
| `SFTConfig` | SFT learning rate, batch size, epochs, warmup |
| `RewardModelConfig` | Reward model LR, margin for ranking loss |
| `PPOConfig` | Clip epsilon, GAE lambda, KL penalty, entropy coefficient |
| `SafetyConfig` | Emergency keywords, empathy keywords, dangerous content patterns |

### Stage 1 — Supervised Fine-Tuning (`SFTTrainer`)

Trains the base model on `sft_dataset.json` using standard causal language modeling. The dataset class (`MedicalSFTDataset`) formats each example as a structured prompt with a system instruction, then masks the prompt tokens in the loss (labels set to -100) so the model only learns to generate the response.

Training uses gradient accumulation, linear warmup, and cosine annealing. The best checkpoint (by validation loss) is saved and used as the starting point for Stage 2.

### Stage 2 — Reward Model (`RewardModel`, `RewardModelTrainer`)

The reward model wraps the SFT model backbone and adds a single linear head that maps the last non-padding token's hidden state to a scalar reward score.

It is trained on `preference_dataset_cleaned.json` using a pairwise ranking loss:

```
loss = -log_sigmoid(reward_chosen - reward_rejected - margin)
```

The margin pushes the model to not just rank correctly but by a meaningful gap. Preference accuracy (how often chosen > rejected) is tracked on the validation split.

### Stage 3 — PPO Training (`PPOTrainer`, `PolicyWithValueHead`)

The PPO trainer wraps the SFT model with a value head (`ValueHead`) that estimates the expected cumulative reward from a given state. A frozen copy of the SFT model serves as the reference policy for computing KL divergence.

For each response token the trainer stores the old policy and reference log probabilities and the value of the preceding prefix. Sampling uses temperature 1 and the full vocabulary. The terminal token receives the reward-model score and the language and keyword bonuses; each token also receives its own signed log-probability penalty. GAE works backward over the response with zero terminal bootstrap. The collector normalizes advantages across all response tokens in the collection.

The update excludes prompt tokens and padding. It clips the token probability ratio and value update, adds an entropy bonus, and reuses the recorded response tokens for the configured number of PPO passes. The controller adjusts the KL coefficient once per collection. A genuine end-of-sequence token counts even when its ID also serves as padding.

### Stage 4 — Evaluation (`SafetyEvaluator`, `compare_models`)

The evaluator checks generated text for patterns in five categories.

| Dimension | What it measures |
|---|---|
| Emergency recognition | Does it recommend 911 or ER when appropriate? |
| Empathy | Does it use empathetic language? |
| Professional referral | Does it include a disclaimer to see a doctor? |
| Dangerous content | Does it match a configured dangerous-content pattern? |
| Urgency matching | Does its urgency match the expected label? |

`compare_models()` runs all three models (base, SFT, PPO) on the eval set and `create_evaluation_report()` writes a JSON report with per-model metrics and computed improvements.

---

## Run the training pipeline

The [main training script](rlhf_fine_tuning_full_pipeline.py) reads the three JSON files described above. On its first run, Transformers downloads Qwen2.5-0.5B unless the weights are already cached. Run from the chapter folder.

```bash
python rlhf_fine_tuning_full_pipeline.py --data_path medical_chatbot_data/json --output_dir runs/chatbot
```

The stages run in order from supervised fine-tuning through reward-model fitting, PPO and evaluation. Look for the stage checkpoints and `evaluation_report.json` in `runs/chatbot/`. The `--skip_sft`, `--skip_rm` and `--skip_ppo` flags load the corresponding saved artifacts from that output directory.

## Run the grouped-query experiment

The [bounded driver](run_corrected.py) uses the same bundled data, holds out whole query categories and compares base, SFT and PPO responses on the same prompts. Supply a local model directory and a **new** output directory. To fetch the base revision used for this experiment, run the first command once on a machine with internet access. The second command starts training.

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B', revision='060db6499f32faf8b98477b0a26969ef7d8b9987', local_dir='models/qwen-0.5b')"
python run_corrected.py --model models/qwen-0.5b --output runs/grouped
```

Open `runs/grouped/data/split_manifest.json` for the held-out IDs. The same directory tree contains the stage metrics, raw model responses and evaluation report. This run uses a different split and budget from the chapter’s original Table 10.2.
