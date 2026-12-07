# Modeling factory production as a Markov decision process

Start with a software subscriber moving between plans. Then use the same idea of a state and a transition to decide which scooters a factory should make.

## Prerequisites and installation

Basic conditional probability and familiarity with Python functions and arrays. A laptop CPU is sufficient. Each notebook generates its own data.

NumPy and pandas build and summarize the simulations. SciPy supplies probability distributions. Matplotlib and seaborn draw the figures. The notebook runner uses nbconvert, ipykernel and jupyter-core. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.13.2. Start in `Chapter02/` and run these commands in a macOS or Linux shell.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name arl-ch02
```

## Run the notebooks

Run the notebooks in this order. Each starts a fresh kernel.

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=arl-ch02 --ExecutePreprocessor.timeout=-1 --output-dir=runs markov_property.ipynb prob_distributions.ipynb mdp_examples.ipynb
```

1. **Subscriber history.** Compare next-state frequencies with and without conditioning on an earlier state. The notebook also writes `markov_plot.png` beside the source notebook. Use a working copy if you want to keep that existing image. [Markov property](markov_property.ipynb)
2. **Demand and production times.** Follow the shape of each distribution before interpreting its parameters. [Probability distributions](prob_distributions.ipynb)
3. **Factory policies.** Compare 30-day simulations. The factory loses an unfilled sale at the end of that day. [Factory example](mdp_examples.ipynb)

The executed notebooks, including cell outputs, are in `runs/`.
