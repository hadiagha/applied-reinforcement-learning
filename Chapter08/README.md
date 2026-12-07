# Deep Q-learning in a treatment simulator

Train a DQN to choose among 15 dose actions in a treatment simulator. The network and its updates are implemented in NumPy.

## Prerequisites and installation

Arrays, replay buffers and the Q-learning update from Chapter 6. A laptop CPU is sufficient. The simulator generates its own cases.

NumPy handles the neural network, replay batches and simulator. Matplotlib displays the training curves, a greedy episode and the outcomes. The versions are pinned in [requirements.txt](requirements.txt).

The examples were checked with Python 3.13.2. Start in `Chapter08/` and run these commands in a macOS or Linux shell.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train and evaluate

```bash
python dqn_treatment_optimization.py
```

The [driver](dqn_treatment_optimization.py) trains for 10,000 episodes and ramps up the difficulty over the first 1,000. The progress messages average the last 20 episodes, while the training figure uses a rolling window of 50. After training, the driver prints a separate success rate for 50 greedy episodes at full difficulty.

The figures open in sequence. Close each one to advance, or set `MPLBACKEND=Agg` before running on a machine without a display. The episode length is at most 30 steps. All outcomes are defined by the simulator.
