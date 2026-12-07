"""A synthetic offer log with known assignment probabilities and counterfactual means."""
import numpy as np

def run(seed=42):
    rng=np.random.default_rng(seed)
    result={}
    def sample(n):
        context=rng.integers(0,2,n)
        offer=rng.integers(0,2,n)
        probabilities=np.array([[.65,.70],[.20,.65]])[context]
        prices=np.array([100.,75.])
        outcome=(rng.random(n)<probabilities[np.arange(n),offer])*prices[offer]
        return context,offer,outcome,probabilities*prices
    cx, offer, y, _=sample(8000)
    pooled=np.array([y[offer==a].mean() for a in (0,1)])
    by_context=np.array([[y[(cx==x)&(offer==a)].mean() for a in (0,1)] for x in (0,1)])
    cx,offer,y,truth=sample(2000)
    result['training_rows']=8000
    result['test_rows']=2000
    target_actions={'context_free':np.full(len(y),pooled.argmax()),'contextual':by_context.argmax(axis=1)[cx]}
    scores={}
    for name,action in target_actions.items():
        matches=action==offer
        value=2*matches*y  # each logged offer had probability one half
        scores[name]=value
        result[name]=dict(accepted=int(matches.sum()),revenue_per_offer=float(value.mean()),
                          exact_conditional_mean=float(truth[np.arange(len(y)),action].mean()))
    diff=scores['contextual']-scores['context_free']
    result['paired_difference'] = [float(diff.mean()),float(1.96*diff.std(ddof=1)/np.sqrt(len(diff)))]
    return result

if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2))
