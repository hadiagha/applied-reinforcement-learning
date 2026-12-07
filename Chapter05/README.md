# Choosing ads and discounts with bandits

Start with uncertainty about a click, compare ways of choosing an ad, then let a discount policy use what it knows about the customer.

## Prerequisites and installation

Familiarity with probabilities, sample means and tabular data. A laptop CPU is sufficient. Keep the supplied Excel workbook beside the LinUCB notebook. The other two notebooks and the randomized exercise generate their inputs.

NumPy, SciPy and Matplotlib support the bandit simulations and plots. pandas and openpyxl read the Excel file, and scikit-learn handles preprocessing. The notebook runner uses nbconvert, ipykernel and jupyter-core. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.13.2. Start in `Chapter05/` and run these commands in a macOS or Linux shell.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name arl-ch05
```

## Run the examples

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=arl-ch05 --ExecutePreprocessor.timeout=-1 --output-dir=runs Ch05_Beta_distribution.ipynb Ch05_MAB_Algorithms.ipynb Ch05_LinUCB.ipynb
python -m experiments.discount_logging_example
```

1. Start with the [beta distribution](Ch05_Beta_distribution.ipynb), then compare the ad-selection policies in the [bandit notebook](Ch05_MAB_Algorithms.ipynb).
2. Run [LinUCB](Ch05_LinUCB.ipynb) on the [discount workbook](customer_data.xlsx). The historical score credits a sale when the policy’s discount matches the logged offer. An unmatched offer scores zero.
3. In the [randomized example](experiments/discount_logging_example.py), both policies receive the same training data and the offer probabilities are known. The script prints the estimated policy values and their paired difference.

Executed notebooks appear in `runs/`. The randomized script prints to the terminal.
