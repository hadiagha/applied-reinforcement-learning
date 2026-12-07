# Planning delivery routes with Monte Carlo tree search

Build a delivery tree, trace how a search visits its nodes, and solve a capacitated routing instance.

## Prerequisites and installation

Familiarity with Python classes, trees and Euclidean distance. A laptop CPU is sufficient. Keep the supplied instance file in the chapter directory when running the solver.

NumPy supplies the numerical operations and Matplotlib draws the routes and convergence curve. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.13.2. Start in `Chapter07/` and run these commands in a macOS or Linux shell.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the three scripts

```bash
python 01_tree_data_structure.py
python 02_tree_search_BFS_DFS.py
python 03_CVRP_solver_MCTS.py
```

The [tree](01_tree_data_structure.py) and [BFS/DFS](02_tree_search_BFS_DFS.py) examples show how routes are represented and visited. The [MCTS solver](03_CVRP_solver_MCTS.py) reads [A-n32-k5](cvrp_instance.txt), prints the incumbent route, and writes `cvrp_solution.png`, `mcts_convergence.png` and `route_details.png` in the working directory. Close plot windows to continue, or set `MPLBACKEND=Agg` on a headless machine.

To compare a route with the benchmark distance of 784, round each edge length before adding the route distances.
