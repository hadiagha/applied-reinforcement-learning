# Applied Reinforcement Learning

### From Business Optimization to LLM Fine-Tuning

<a href="https://www.manning.com/books/applied-reinforcement-learning">
  <img src="book_cover.jpg" alt="Applied Reinforcement Learning" width="300" align="right"/>
</a>

This is the official code repository for [**Applied Reinforcement Learning**](https://www.manning.com/books/applied-reinforcement-learning), published by Manning Publications.

Reinforcement learning (RL) is one of the most powerful paradigms in machine learning for sequential decision making, yet most resources focus on games and simulations. This book bridges the gap between RL theory and real-world applications, showing you how to formulate, model, and solve practical optimization problems using RL — from warehouse logistics and dynamic pricing to treatment optimization and large language model fine-tuning.

Whether you are a data scientist, ML engineer, operations researcher, or software developer, this book equips you with a hands-on toolkit to apply RL to the kinds of messy, constrained, high-stakes problems you encounter in industry.

---

## What You Will Learn

- How to frame real-world business problems as Markov Decision Processes
- Designing custom RL environments with domain-specific constraints and reward engineering
- Classical and tabular RL methods: Dynamic Programming, Bandits, Q-Learning, SARSA, and Monte Carlo Tree Search
- Deep RL with DQN and Policy Gradient methods for high-dimensional problems
- Fine-tuning Large Language Models using PPO, GRPO, and RLVR

---

## Table of Contents and Code

### Part 1: Fundamentals — Building a Reinforcement Learning Toolkit

| Chapter | Title | Code |
|---------|-------|------|
| 1 | Real-world decision-making with Reinforcement Learning | — |
| 2 | Modeling factory production as a Markov decision process | [Chapter 2](Chapter02/) |
| 3 | Building custom environments for picking, pricing and packing | [Chapter 3](Chapter03/) |

### Part 2: Reinforcement Learning for Business Optimization

| Chapter | Title | Code |
|---------|-------|------|
| 4 | Allocating a project budget with dynamic programming | [Chapter 4](Chapter04/) |
| 5 | Choosing ads and discounts with bandits | [Chapter 5](Chapter05/) |
| 6 | Learning when to order fuel with tabular RL | [Chapter 6](Chapter06/) |
| 7 | Planning delivery routes with Monte Carlo tree search | [Chapter 7](Chapter07/) |

### Part 3: Deep Reinforcement Learning for Business Optimization

| Chapter | Title | Code |
|---------|-------|------|
| 8 | Deep Q-learning in a treatment simulator | [Chapter 8](Chapter08/) |
| 9 | Controlling data center cooling with policy gradients | [Chapter 9](Chapter09/) |

### Part 4: Reinforcement Learning for Large Language Models Fine-Tuning

| Chapter | Title | Code |
|---------|-------|------|
| 10 | Fine-tuning a patient-support chatbot with PPO | [Chapter 10](Chapter10/) |
| 11 | Training on verifiable financial answers with GRPO | [Chapter 11](Chapter11/) |
| 12 | Building a portfolio simulator with news signals and RL | [Chapter 12](Chapter12/) |

---

## Hands-On Projects

Throughout the book you will build and solve real-world optimization problems, including:

- **Warehouse Order Picking** — Design an RL environment for a robot navigating a warehouse grid to fulfill orders efficiently.
- **Perishable Product Dynamic Pricing** — Train an agent to set optimal prices for products with limited shelf life.
- **Trailer Loading and Packing** — Solve 3D bin-packing problems to maximize trailer space utilization.
- **Resource Allocation with Dynamic Programming** — Find optimal policies for constrained resource distribution.
- **Ad Campaign Optimization with Bandits** — Balance exploration and exploitation for personalized ad targeting and dynamic discounting.
- **Gas Station Fuel Purchase Scheduling** — Use Q-Learning and SARSA to minimize fuel purchasing costs over time.
- **Capacitated Vehicle Routing (CVRP)** — Solve vehicle routing problems with Monte Carlo Tree Search.
- **Treatment Optimization with DQN** — Apply Deep Q-Networks to sequential treatment decision making.
- **Data Center Cooling Optimization** — Use REINFORCE with Transformer-based policies to optimize energy consumption.
- **LLM Fine-Tuning with PPO, GRPO, and RLVR** — Align and improve large language model reasoning using modern RL techniques.

---

## Getting Started

The optional [Essential Python for RL in Business notebook](essential_python_for_rl_bussiness.ipynb) covers the Python, business calculations and PyTorch examples used in the book. The filename matches the published link. Chapter 1 is conceptual. For other examples, use the requirements file and instructions in the chapter folder.

### Choose an environment

| Where you are starting | Prerequisites |
|---|---|
| Chapter 1 | Read the decision examples directly. There is no chapter program or package installation. |
| Optional Python primer | Python 3.12 (tested with 3.12.10) and a laptop CPU. The notebook uses NumPy, pandas, Matplotlib, scikit-learn, PyTorch and the Jupyter runner. [Pinned libraries](requirements-primer.txt) |
| Chapters 2–8 | The chapter examples were checked on a Mac with Python 3.13.2. A CPU is sufficient. Start with the chapter README above for its libraries, inputs and first command. |
| Chapters 9–12 | The Mac checks used Python 3.12.10. Each README separates a local example from longer training and identifies any required model, data, credentials or GPU. |

Start a fresh environment in the folder you are working in. On Windows, create it with `py -3.12 -m venv .venv` (or `-3.13` for Chapters 2–8) and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. On a CUDA training machine, check `python -c "import torch; print(torch.cuda.is_available())"` after installing the chapter requirements. The training examples that select CUDA automatically need this check to print `True` to use the GPU.

### Run the optional primer

From the repository root on macOS or Linux, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-primer.txt
python -m ipykernel install --sys-prefix --name arl-primer
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=arl-primer --ExecutePreprocessor.timeout=-1 --output-dir=runs essential_python_for_rl_bussiness.ipynb
```

Open the executed notebook in `runs/`. The last cell checks the online network update, the return from a terminal transition, and the target network’s weight update. For interactive work, open the source in your notebook editor and select the registered kernel.

---

## About the Book

[**Applied Reinforcement Learning**](https://www.manning.com/books/applied-reinforcement-learning) is published by [Manning Publications](https://www.manning.com/). You can purchase the book or access the MEAP (Manning Early Access Program) at:

**[https://www.manning.com/books/applied-reinforcement-learning](https://www.manning.com/books/applied-reinforcement-learning)**

---

## About the Author

**Hadi Aghazadeh** is a Senior Data Scientist at Enverus, where he builds machine learning, optimization, and AI systems for large-scale forecasting and decision-making in energy. Before joining Enverus, he was a Machine Learning Engineer at Bits In Glass, developing AI and generative AI solutions for real-world business challenges. Over the course of more than seven years, he has led and contributed to projects in reinforcement learning, optimization, fraud detection, dynamic pricing, supply chain decision-making, and logistics.

He holds a PhD from the University of Calgary, where his research explored how reinforcement learning and operations research can solve large-scale planning and scheduling problems. His work has been published in *Transportation Research Part C* and presented at conferences including ACM KDD and ACM SIGSPATIAL.

Hadi is especially interested in closing the gap between theory and practice: taking ideas that work in papers and making them work under real operational pressure. He has received several distinctions for his work, including first place in the AMII Reinforcement Learning Competition and the Alberta Innovates Scholarship.

---

## License

The code in this repository is provided for educational purposes to accompany the book. Please refer to the [Manning license](https://www.manning.com) for terms of use.
