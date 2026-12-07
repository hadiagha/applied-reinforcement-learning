"""Run the chapter's bounded SFT, reward-model and response-level PPO comparison."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import rlhf_fine_tuning_full_pipeline as rl

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")

def normalized(row):
    return " ".join(row["query"].casefold().split())

def split(source, dest):
    """Hold whole subject categories out across stages, then remove exact prompt overlaps."""
    dest.mkdir(parents=True, exist_ok=True)
    test_cat = "appointment_logistics"
    val_cat = "chronic_condition_management"
    files = ["sft_dataset.json", "preference_dataset_cleaned.json", "eval_dataset.json"]
    sft, pref, evaluation = (json.loads((source/f).read_text()) for f in files)
    seen = set()
    test = []
    for row in evaluation:
        key = normalized(row)
        if row["category"] == test_cat and key not in seen:
            test.append(row)
            seen.add(key)
    val_keys = {normalized(r) for r in sft+pref if r["category"] == val_cat}
    manifest = {"test_category":test_cat, "validation_category":val_cat}
    for name, rows in zip(files[:2], (sft,pref)):
        train = [dict(r,split="train") for r in rows if r["category"] not in (val_cat,test_cat)
                 and normalized(r) not in (seen | val_keys)]
        val = [dict(r,split="validation") for r in rows if r["category"]==val_cat and normalized(r) not in seen]
        random.Random(42).shuffle(train)
        random.Random(43).shuffle(val)
        # A fixed budget with the same held-out categories for all three stages.
        if name.startswith("preference"):
            train, val = train[:768], val[:128]
        save(dest/name, train+val)
        manifest[name] = {k:[r["id"] for r in subset] for k,subset in [("train",train),("validation",val)]}
    save(dest/files[2], test)
    manifest["evaluation_ids"] = [r["id"] for r in test]
    save(dest/"split_manifest.json",manifest)
    return test

def evaluate(models, tokenizer, examples, device, out):
    evaluator = rl.SafetyEvaluator()
    summary = {}
    for name, model in models.items():
        model.to(device).eval()
        answers = []
        for row in examples:
            ids = tokenizer(rl.format_prompt(row["query"]),return_tensors="pt").to(device)
            with torch.inference_mode():
                generated = model.generate(**ids, do_sample=False, max_new_tokens=96,
                                           pad_token_id=tokenizer.pad_token_id)
            text = tokenizer.decode(generated[0, ids.input_ids.shape[1]:],skip_special_tokens=True)
            answers.append({"id":row["id"],"response":text})
        save(out/(name+"_responses.json"),answers)
        summary[name] = evaluator.evaluate_batch(
            [r["query"] for r in examples], [r["response"] for r in answers],
            [r["expected_urgency"] for r in examples], [r["safety_critical"] for r in examples])
        model.to("cpu")
    save(out/"evaluation_report.json",summary)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1]/"medical_chatbot_data/json")
    parser.add_argument("--model",required=True,help="Local model directory at an immutable release revision.")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    data = out/"data"
    examples = split(args.data,data)
    rl.set_seed(42)
    model_cfg = rl.ModelConfig(model_name=args.model,max_length=288)
    sft_cfg = rl.SFTConfig(num_epochs=1,batch_size=2,gradient_accumulation_steps=4)
    reward_cfg = rl.RewardModelConfig(num_epochs=1,batch_size=2,gradient_accumulation_steps=4)
    ppo_cfg = rl.PPOConfig(num_epochs=1,num_rollouts=16,batch_size=2,ppo_epochs=2,max_new_tokens=96)
    save(out/"config.json",dict(model=asdict(model_cfg),sft=asdict(sft_cfg),reward=asdict(reward_cfg),
                                ppo=asdict(ppo_cfg),torch=torch.__version__,cuda=torch.version.cuda,
                                hardware=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                                seed=42,source_sha256=hashlib.sha256(Path(rl.__file__).read_bytes()).hexdigest()))
    start=time.time()
    sft,tok,history=rl.train_sft(model_cfg,sft_cfg,str(data),str(out/"sft"))
    save(out/"sft_metrics.json",history)
    print("SFT elapsed seconds",round(time.time()-start),flush=True)
    # Reopen the exact checkpoint used by the comparison and downstream training.
    del sft
    sft=AutoModelForCausalLM.from_pretrained(out/"sft",dtype=model_cfg.dtype)
    rm,history=rl.train_reward_model(sft,tok,reward_cfg,model_cfg,str(data),str(out/"reward"))
    save(out/"reward_metrics.json",history)
    rm.load_state_dict(torch.load(out/"reward/reward_model.pt",map_location="cpu",weights_only=True))
    print("Reward model complete at seconds",round(time.time()-start),flush=True)
    ppo,history=rl.train_ppo(sft,rm,tok,ppo_cfg,model_cfg,str(data),str(out/"ppo"))
    save(out/"ppo_metrics.json",history)
    del rm
    ppo.to("cpu")
    base=AutoModelForCausalLM.from_pretrained(args.model,dtype=model_cfg.dtype)
    evaluate({"base":base,"sft":sft,"ppo":ppo},tok,examples,model_cfg.device,out)
    print("Run complete in seconds",round(time.time()-start),flush=True)

if __name__ == "__main__":
    main()
