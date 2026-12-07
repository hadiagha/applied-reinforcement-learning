# Allocating a project budget with dynamic programming

Work out how to spend a finite project budget one decision at a time. The notebook lets you inspect what the policy chooses from each state.

## Prerequisites and installation

Basic Python, arrays, and the Chapter 2 ideas of state, action and discounted return. The project definitions are included in the notebook. A laptop CPU is sufficient.

NumPy holds values and policies, pandas organizes results, and Matplotlib and seaborn produce plots. The notebook runner uses nbconvert, ipykernel and jupyter-core. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.13.2. Start in `Chapter04/` and run these commands in a macOS or Linux shell.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name arl-ch04
```

## Solve the project example

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=arl-ch04 --ExecutePreprocessor.timeout=-1 --output-dir=runs resource_allocation_problem.ipynb
```

Open the executed notebook in `runs/`. Follow the initial allocation with 12 budget units through the example. The improvement loop stops when the actions stabilize. The final check solves the value of repeated inaction separately and checks the actions before the simulation. The shelf example in the manuscript is a separate hand calculation. [Project notebook](resource_allocation_problem.ipynb)
