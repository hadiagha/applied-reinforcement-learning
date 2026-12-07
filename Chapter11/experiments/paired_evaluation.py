"""Rescore identical greedy completions from the base model and saved adapter."""
import argparse
import json
import random
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
import grpo_rlvr_finqa_full_pipeline as original
from .score_financial_answer import verify

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True)
    ap.add_argument('--adapter',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--n',type=int,default=300)
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument("--device",choices=["mps","cpu","cuda"],default=None)
    args=ap.parse_args()
    records=original.load_finqa(args.data)
    selected=random.Random(1042).sample(sorted(records,key=lambda r:r['id']),args.n)
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=original.ModelConfig(model_name=args.model,max_new_tokens=512)
    if args.device:
        cfg.device=args.device
        if args.device=="mps": cfg.dtype=torch.bfloat16
    tok=AutoTokenizer.from_pretrained(args.model,padding_side='left')
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=cfg.dtype,attn_implementation="eager" if cfg.device=="mps" else "sdpa").to(cfg.device)
    original.inject_lora(model,original.LoRAConfig())
    weights=torch.load(args.adapter,map_location='cpu',weights_only=True)
    own={k:p for k,p in model.named_parameters() if 'lora_' in k}
    assert own.keys()==weights.keys() and own
    assert all(a.shape==weights[k].shape for k,a in own.items())
    assert any(torch.count_nonzero(t) for k,t in weights.items() if 'lora_B' in k)
    with torch.no_grad():
        for k,t in weights.items(): own[k].copy_(t)
    model.eval()
    rc=original.GRPOConfig()
    rows_file=args.out/'paired_outputs.jsonl'
    previous=[json.loads(l) for l in rows_file.read_text().splitlines()] if rows_file.exists() else []
    done={r['id'] for r in previous}
    wanted=[r['id'] for r in selected]
    assert done.issubset(wanted) and len(previous)==len(done)
    (args.out/'sample_ids.json').write_text(json.dumps(wanted,indent=2))
    rows=[r for r in selected if r['id'] not in done]
    with rows_file.open('a',buffering=1) as f:
        for start in range(0,len(rows),args.batch):
            batch=rows[start:start+args.batch]
            prompts=[original.build_prompt(r,tok,1536) for r in batch]
            enc=tok(prompts,return_tensors='pt',add_special_tokens=False,padding=True).to(cfg.device)
            output=[dict(id=r['id'],gold=r['qa']['exe_ans']) for r in batch]
            for name,enabled in [('base',False),('tuned',True)]:
                original.set_lora_enabled(model,enabled)
                with torch.inference_mode():
                    last_logits=model(**enc).logits[:,-1,:]
                    if not torch.isfinite(last_logits).all():
                        raise ValueError("Non-finite prompt logits; check the device and datatype before scoring")
                    ids=model.generate(**enc,do_sample=False,max_new_tokens=512,pad_token_id=tok.pad_token_id)
                texts=tok.batch_decode(ids[:,enc.input_ids.shape[1]:],skip_special_tokens=True)
                if all(text and len(set(text.strip()))==1 and len(text.strip())>=32 for text in texts):
                    raise ValueError("Degenerate repeated-character batch; inspect precision and masking before scoring")
                for record,text,row in zip(batch,texts,output):
                    legacy=original.compute_reward(text,record['qa']['exe_ans'],rc)['correct']
                    corrected,reason=verify(text,record['qa'],rc.answer_tol)
                    row[name]=dict(text=text,original=legacy,corrected=corrected,reason=reason)
            for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
            print('Paired completions',min(start+args.batch,len(rows)),'/',len(rows),'timestamp',time.time(),flush=True)
    results=[json.loads(s) for s in rows_file.read_text().splitlines()]
    assert len(results)==len(wanted)
    out={'n':len(results)}
    for name in ('base','tuned'):
        out[name]={score:sum(r[name][score] for r in results) for score in ('original','corrected')}
    for score in ('original','corrected'):
        out[score+'_pairs']={pair:sum((int(r['base'][score]),int(r['tuned'][score]))==(int(pair[0]),int(pair[1])) for r in results) for pair in ['00','01','10','11']}
    (args.out/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__': main()
