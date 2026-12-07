# Building environments for picking, pricing and packing

Each environment starts with a business rule. Run one step, look at the observation and reward, then use the integration checks to test what happened.

## Prerequisites and installation

Python classes, arrays, and the idea of an environment step. A laptop CPU is sufficient. The warehouse layout, demand and boxes are defined in the examples.

NumPy represents state, Matplotlib draws the environments in two and three dimensions, and pytest runs the integration checks. The notebook runner uses nbconvert, ipykernel and jupyter-core. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.13.2. Start in `Chapter03/` and run these commands in a macOS or Linux shell.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name arl-ch03
```

## Run an environment

Start with the warehouse. From the chapter directory, run the following commands.

```bash
cd 01_warehouse_robot_env
python 01_robot_warehouse_env.py
python test_integration.py
python -m pytest -q test_integration.py
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=arl-ch03 --ExecutePreprocessor.timeout=-1 --output-dir=runs robot_evolution.ipynb
```

For the other two cases, start in the indicated folder and use the same sequence. You can run each integration file directly for the scripted checks and with pytest for the collected tests.

| Start in | Environment script | Integration checks | Notebook |
|---|---|---|---|
| [Warehouse](01_warehouse_robot_env/) | `01_robot_warehouse_env.py` | `test_integration.py` | `robot_evolution.ipynb` |
| [Dynamic pricing](02_dynamic_pricing_env/) | `02_dynamic_pricing_env.py` | `test_dynamic_pricing_integration.py` | `pricing_evolution.ipynb` |
| [Trailer packing](03_trailer_packing_env/) | `03_trailer_loading_env.py` | `test_trailer_loading_integration.py` | `trailer_loading_evolution_simple.ipynb` |

In the trailer folder, `python box_orientations.py` shows how the same box can be rotated. The scripts display plot windows. Close a window to continue, or set `MPLBACKEND=Agg` for a terminal-only run. The executed notebook goes in the case’s `runs/` directory.
