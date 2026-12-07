"""Train once and compare frozen cooling controllers on identical simulated conditions."""
import argparse,itertools,json,time
from pathlib import Path
import torch
import datacenter_reinforce_transformer as rl

@torch.inference_mode()
def evaluate(cfg,seed,episodes,model=None,gains=None):
    rl.set_seed(seed)
    env=rl.DataCenterEnv(cfg,batch_size=episodes)
    obs=env.reset()
    if model is None:
        policy=rl.HeuristicController(cfg)
        policy.kp_temp,policy.ki_temp,policy.kp_dp=gains
        policy.reset(episodes)
    else: model.eval()
    metrics={name:torch.zeros(episodes,device=cfg.device) for name in ('cost','energy_cost','temp_violations','dp_violations')}
    for _ in range(cfg.horizon):
        action=policy.get_action(obs) if model is None else model.get_action_and_value(obs,deterministic=True)[0]
        obs,reward,_,info=env.step(action)
        metrics['cost']-=reward
        for k in ('energy_cost','temp_violations','dp_violations'):
            metrics[k]+=info[k]/cfg.horizon
    return {k:v.cpu() for k,v in metrics.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    cfg=rl.Config(n_updates=args.updates)
    if args.smoke: cfg.batch_size=2; cfg.horizon=8; cfg.n_updates=2
    args.output.mkdir(parents=True,exist_ok=True)
    rl.set_seed(cfg.seed)
    tic=time.time()
    model,history=rl.train(cfg)
    torch.save(model.state_dict(),args.output/'cooling.pt')
    original=(.15,.02,.1)
    candidates=list(itertools.product([.075,.15,.30],[.01,.02,.04],[.05,.10,.20]))
    tuned=min(candidates,key=lambda g:evaluate(cfg,90000,20,gains=g)['cost'].mean().item())
    trials={k:evaluate(cfg,100000,200,**av) for k,av in [('learned',dict(model=model)),('original_pi',dict(gains=original)),('validation_pi',dict(gains=tuned))]}
    means={k:{m:t.mean().item() for m,t in v.items()} for k,v in trials.items()}
    delta=trials['learned']['cost']-trials['validation_pi']['cost']
    result=dict(updates=cfg.n_updates,batch=cfg.batch_size,horizon=cfg.horizon,training_seed=cfg.seed,
                evaluation_seed=100000,evaluation_size=200,tuned_gains=tuned,means=means,
                paired_cost_delta=delta.mean().item(),approx_95_halfwidth=1.96*delta.std().item()/(len(delta)**.5),
                seconds=time.time()-tic)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    torch.save(trials,args.output/'episode_metrics.pt')
    print(result)
if __name__=='__main__': main()
