# Training on verifiable financial answers with GRPO

Check how the verifier scores a financial answer before loading a language model. Then train a LoRA adapter on FinQA or evaluate an adapter you already have.

## Prerequisites and installation

Familiarity with token generation, LoRA and group-relative rewards. The verifier runs on a CPU. For training, use a CUDA-enabled PyTorch environment and local space for base weights, the adapter and evaluation output. The first model load downloads the weights unless you supply a local model directory.

PyTorch performs training and generation. Transformers loads the model and tokenizer, tqdm displays progress, NumPy handles numerical work, and Jinja2 supports the chat template. The project implements LoRA directly. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.12.10. Start in `Chapter11/` and run these commands in a macOS or Linux shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Check the verifier

```bash
python score_financial_answer.py
```

The [fixtures](score_financial_answer.py) check how the scorer handles signed amounts, percentages and ambiguous answers. They run offline without model weights. The [FinQA folder](FinQA_dataset/) contains the labeled examples, including `train.json` and `test.json`.

## Train or evaluate an adapter

```bash
python grpo_rlvr_finqa_full_pipeline.py --data_path FinQA_dataset --model_name Qwen/Qwen2.5-1.5B-Instruct --output_dir runs/finqa
```

This command chooses the 1.5B Instruct model explicitly. The script’s default is 3B. It writes `runs/finqa/lora_adapter.pt` and `evaluation_report.json`. The default verifier uses the final answer and unit evidence. To use the scoring convention behind the chapter’s original table, select `--verifier historical`. Model size and verifier alone do not reproduce the historical training budget. [Training driver](grpo_rlvr_finqa_full_pipeline.py)

To compare the same base model with the saved adapter on the same questions, run the following command after training. If you bring your own adapter, supply its matching base model and adapter file.

```bash
python paired_evaluation.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter runs/finqa/lora_adapter.pt --data FinQA_dataset/test.json --out runs/finqa-paired
```

The [paired evaluator](paired_evaluation.py) defaults to 300 questions. It records both completions and both verifier scores. Give each distinct model/adapter pair its own output directory so a resumed run uses the same inputs.
