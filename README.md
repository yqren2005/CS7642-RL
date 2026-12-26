# CS7642: Reinforcement Learning

Coursework, homework assignments, and projects for Georgia Tech's **CS7642 Reinforcement Learning** course (`yqren2005/CS7642-RL`), covering Markov Decision Processes (MDPs), Temporal-Difference learning, value-function approximation, Deep Q-Networks (DQN), and Multi-Agent Reinforcement Learning.

## Repository Structure

```text
CS7642-RL/
├── HW1/          # Planning in MDPs (Value Iteration & Policy Iteration)
├── HW2/          # Lambda-Return (TD(λ) return estimators)
├── HW3/          # SARSA (On-policy TD control)
├── HW4/          # Q-Learning (Off-policy TD control)
├── HW5/          # Bar Brawl (Online KWIK exploration & learning)
├── HW6/          # Rock, Paper, Scissors (Game-theoretic & multi-agent RL)
├── P1/           # Project 1: TD(λ) & Sutton's 1988 Random Walk experiments
├── P2/           # Project 2: Lunar Lander (SARSA vs. Deep Q-Networks)
├── P3/           # Project 3: Multi-Agent Soccer (Friend-Q, Foe-Q, & CE-Q)
├── .gitignore    # Git ignore rules tracking only selected coursework folders
└── README.md     # Repository documentation
```

## Coursework Overview

### Homework Assignments
* **`HW1/` — Planning in MDPs:** Value iteration, policy iteration, and MDP planning implementations (`hw1.py`, `hw1_pi.py`, `demo_mdp.ipynb`, `test.py`).
* **`HW2/` — λ-Return:** Implementation and evaluation of λ-return estimators (`hw2.py`).
* **`HW3/` — SARSA:** On-policy Temporal-Difference control with SARSA (`Sarsa.ipynb`).
* **`HW4/` — Q-Learning:** Off-policy Temporal-Difference control with Q-Learning (`Q_learning.ipynb`).
* **`HW5/` — Bar Brawl (KWIK Learning):** Online Knows-What-It-Knows (KWIK) exploration and learning algorithms (`hw5.ipynb`, `online_kwik.ipynb`).
* **`HW6/` — Rock, Paper, Scissors:** Game-theoretic and multi-agent reinforcement learning equilibria (`hw6.ipynb`).

### Projects
* **`P1/` — TD(λ) & Random Walk:** Replication and analysis of Sutton's 1988 Temporal-Difference learning experiments (`p1.py`, `p1.ipynb`, `report.pdf`).
* **`P2/` — Lunar Lander:** Continuous-state control comparing tabular/linear SARSA and Deep Q-Networks (DQN) with hyperparameter tuning (`P2_DQN_best.ipynb`, `P2_Sarsa_best.ipynb`, `DQN_tunning.py`, `Sarsa_tunning.py`, `report.pdf`).
* **`P3/` — Multi-Agent Soccer (Friend-Q, Foe-Q, & CE-Q):** Zero-sum and general-sum Markov games implementing Q-Learning, Friend-Q, Foe-Q, and Correlated Equilibrium Q-Learning (`Q_Learner_Friend_Q.py`, `Foe_Q_CE_Q.py`, `P3.ipynb`).

## Setup & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/yqren2005/CS7642-RL.git
cd CS7642-RL
```

### 2. Install Dependencies
```bash
pip install numpy pandas matplotlib scipy jupyter gym torch
```

### 3. Run Scripts & Notebooks
Navigate into any homework (`HW1`–`HW6`) or project (`P1`–`P3`) directory and run the corresponding Python script or Jupyter notebook:

```bash
jupyter notebook
```
