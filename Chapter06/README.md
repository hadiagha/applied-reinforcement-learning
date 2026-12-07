# Learning when to order fuel with tabular RL

First estimate what one seating rule is worth. Then follow how ordering decisions affect fuel inventory over a 30-day episode.

## Prerequisites and installation

Chapter 2’s state and reward definitions, plus a basic understanding of discounted returns. A laptop CPU is sufficient. Both examples simulate the arrivals and demand.

NumPy and pandas handle the simulated data. Matplotlib and seaborn plot learning curves and inventory. The notebook runner uses nbconvert, ipykernel and jupyter-core. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.13.2. Start in `Chapter06/` and run these commands in a macOS or Linux shell.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name arl-ch06
```

## Run the examples

```bash
mkdir -p runs
(cd runs && python ../prove_td_short.py)
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=arl-ch06 --ExecutePreprocessor.timeout=-1 --output-dir=runs fuel_inventory.ipynb
```

The [restaurant script](prove_td_short.py) prints sampled and analytic values by hours remaining and writes `runs/td_convergence.png`. Close its plot window to proceed, or set `MPLBACKEND=Agg` on a headless machine.

The [fuel notebook](fuel_inventory.ipynb) trains five agents for 15,000 episodes each. The reward curves include exploration. Inspect the inventory and sales trace to see what a single ordering policy does during one month. The executed notebook is in `runs/`.
