# Multi-Agent Reinforcement Learning and Evolutionary Computing for Combinatorial Board Game Optimization

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-Pygame-green.svg)](https://www.pygame.org/)
[![Paradigm](https://img.shields.io/badge/paradigm-RL%20%26%20Evolutionary-orange.svg)](https://en.wikipedia.org/wiki/Reinforcement_learning)

>  **Academic Context:** Final Course Project (Phase 2) — Artificial Intelligence, Winter 2025 (Jan–Feb)  
>  **Core Paradigm:** Model-Free Tabular RL vs. Global Evolutionary Optimization  


This repository contains an advanced Artificial Intelligence benchmark suite implemented for the complex combinatorial board game **Hand of the King** (based on the original tabletop design by Bruno Cathala). The project explores the boundaries between model-free **Temporal-Difference Reinforcement Learning (Q-Learning)** and **Global Evolutionary Parameter Optimization (Genetic Algorithms)** when subjected to severe state-space combinatorics, non-linear heuristic spaces, and multi-phase stochastic decision boundaries (Companion Cards).

The core codebase shifts away from simple hand-tuned heuristic baselines toward highly adaptive agents that balance long-term expected returns with immediate multi-tiered tactical advantages.

---

## 🔬 State-Space Abstraction vs. Exploding Combinatorics

When dealing with a grid-based combinatorial game on a $6 \times 6$ layout with 36 discrete cards partitioned across 7 distinct houses with varying frequencies, tracking the exact grid state configuration results in an unmanageable state-space explosion ($>36!$). This repository serves as an empirical study on mitigating the **Curse of Dimensionality** using two fundamentally distinct algorithmic paradigms:

```text
                                  [ Environment State (6x6 Grid) ]
                                                 │
                   ┌─────────────────────────────┴─────────────────────────────┐
                   ▼                                                           ▼
    [ Paradigm 1: Evolutionary Policy ]                        [ Paradigm 2: Tabular Reinforcement Learning ]
                   │                                                           │
        Real-Valued Chromosomes                                   State Abstraction & Compression
    (Global Heuristic Parameter Search)                                        │
                   │                                     ┌─────────────────────┼─────────────────────┐
        ┌──────────┴──────────┐                          ▼                     ▼                     ▼
        ▼                     ▼                  [ Exact Tabular ]     [ Compact State ]     [ 6D Feature Hybrid ]
  [ Static Weight ]   [ Combinatorial Trees ]    Permutation-Invariant   3D Sparse Vector    Dense Topographic Mapping
    Vector Search        Deterministic Look-Ahead    Canonical Banners     Pure MDP Utilities      Shaped Multi-Tiered Rewards

```

### 1. The Reinforcement Learning Frontier

* **Canonical Macro-Structural Mapping (`q_learning_exact.py`)**: Exploits structural symmetry by reducing the grid to an ordered, permutation-invariant canonical form tracking only player and opponent banner distributions. This provides absolute structural tracking at macro levels while discarding localized grid noise.
* **Severe State Aggregation (`q_learning_compact.py`)**: Compresses thousands of physical states into a dense 3D discrete matrix focused solely on immediate capture potential and absolute banner counts. This maximizes policy generalization and forces immediate tabular convergence.
* **Feature-Engineered Approximation (`q_learning_hybrid.py`)**: Projects the board state onto a 6-dimensional topographic feature space, tracking house monopoly thresholds, asset velocities, and rival advantage metrics.

### 2. The Evolutionary Frontier

* **Artificial Chromosome Scaling (`genetic_heuristic.py`)**: Uses a population-driven search to discover optimal scalar parameters across a set of interconnected tactical dimensions (e.g., board flexibility, tactical blocking, and house rarity).
* **Deterministic Combinatorial Tree Search (`generic_offline_training.py`)**: Solves the problem of delayed multi-phase companion interactions by embedding an exact, exhaustive look-ahead tree search inside an evolutionary offline training loop. This eliminates random fallbacks and greedily optimizes complex card mechanics.

---

##  Core Architecture & Agent Framework

### 1. Canonical Exact State Q-Learning (`q_learning_exact.py`)

* **Paradigm**: Exact Tabular Q-Learning utilizing macro-structural transitions.
* **State Encoding**: Employs an ordered layout of controlled houses to construct a permutation-invariant string representation:
$$s = \left( \text{sort}(B_{player}), \text{sort}(B_{opponent}) \right)$$


This structure eliminates redundant state configurations for identical asset portfolios.
* **Update Dynamics**: Implements off-policy Bellman bootstrapping:
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$


* **Architecture**: Built with a dual-mode pipeline that transitions smoothly between real-time inference loops and a decoupled offline self-play training architecture.

### 2. Minimalist Compact Q-Learning (`q_learning_compact.py`)

* **Paradigm**: Tabular Reinforcement Learning via Extreme State Aggregation.
* **State Mapping**: Maps sparse board conditions into a low-dimensional 3D vector:
$$\phi(s) = \begin{bmatrix} N_{\text{player banners}} & N_{\text{opponent banners}} & I_{\text{banner gain bit}} \end{bmatrix}$$


This aggressive compression forces ultra-fast policy convergence by mapping highly distinct grid states to core strategic primitives.
* **Reward Signal**: Relies on an unshaped environmental reward metric based solely on banner differentials ($\pm 10$ points per banner transition), preventing local sub-optimal convergence caused by heuristic biases.
* **TD Update Isolation**: Utilizes a single-step local Temporal-Difference (TD-0) update rule. By omitting multi-step look-ahead chains, it prevents feature-variance propagation from destabilizing the heavily aggregated state space.

### 3. Feature-Engineered Hybrid Agent (`q_learning_hybrid.py`)

* **Paradigm**: Topographic Feature-Engineered Q-Learning.
* **State Abstraction**: Maps environment states into a dense 6-dimensional feature vector:
1. `h_banner_gain_val`: Instantaneous delta in player banner ownership.
2. `h_secure`: Binary flag indicating if the house acquisition surpasses the strict mathematical monopoly threshold ($>\lfloor N_{\text{house}} / 2 \rfloor$).
3. `h_opp_house_val`: Counter tracking opposing card concentration within the target house.
4. `h_priority`: Base house scarcity factor derived from the maximum initial card distribution.
5. `h_winning`: Absolute margin of banner dominance.
6. `h_companion_val`: End-state trigger checking if the move completely exhausts a house to yield a companion asset.


* **Reward Function**: Implements a comprehensive, shaped reward system:
$$R = 15 \cdot \Delta \mathcal{B} + 8 \cdot \mathbf{1}_{\text{monopoly}} + 4 \cdot \mathbf{1}_{\text{disrupt}} + 5 \cdot \Delta \text{margin}$$


* **Forward Simulation Engine**: Runs an explicit look-ahead forward simulation across the action space to compute $\max_{a'} Q(s', a')$ for true Bellman optimality updates.

### 4. Evolutionary Real-Valued Heuristic (`genetic_heuristic.py`)

* **Paradigm**: Real-Valued Genetic Algorithm for Parameter Optimization.
* **Chromosome Structure**: Models high-level gameplay strategies as a 7-gene dictionary of real-valued scalar weights:
$$\mathbf{w} = \{ \text{banners}, \text{strategic}, \text{block}, \text{rare}, \text{cards}, \text{flexibility}, \text{companion} \}$$


* **Heuristic Scoring Engine**: Evaluates immediate board moves by scaling key game features against the evolved chromosome:
* *Flexibility Metric*: Grants higher scores if Varys rests within the central $4 \times 4$ sub-grid, preserving high directional branching factors for future turns.
* *Tactical Blocking*: Detects and weights moves that interrupt opponent houses with $\geq 2$ cards.
* *Companion Acquisition*: Awards a bonus when a house is completely exhausted to trigger companion card actions.


* **Evolutionary Operators**: Uses a population size of 20 over 50 generations with uniform stochastic crossover and a random gene mutation rate of **0.1**.

### 5. Multi-Phase Evolutionary Combinatorial Tree (`generic_offline_training.py`)

* **Paradigm**: Hybrid Genetic Algorithm integrated with Exact Combinatorial Action Trees.
* **The Companion Phase Problem**: Traditional heuristic models fail when companion cards (e.g., *Jon Snow, Ramsay Bolton, Jaqen H'ghar*) introduce multi-phase action selections. This agent completely eliminates stochastic fallbacks during these complex choice environments.
* **Combinatorial Search Expansion**: When a companion phase triggers, the agent expands the entire valid action-state tree:
$$a^*_{\text{companion}} = \arg\max_{a \in A_{\text{tree}}} f_{\text{eval}}(a \,|\, \mathbf{w}_{\text{optimized}})$$


For high-cardinality splits (e.g., *Ramsay*), it caps the expansion at 20 distinct combinations to control computational overhead.
* **Spatial Concentration Evaluation (`h_house_loc`)**: Tracks rows and columns across the $6 \times 6$ layout to measure the physical concentration of target houses, allowing it to predict and prioritize sweep movements.

---

##  Strategic Exploration & Convergence Mechanics

Rather than relying on fixed heuristic fallbacks or simple exploration constraints, the reinforcement learning models drive autonomous exploration through **Optimistic Initial Values**:

* **Optimistic Bounds**: Unvisited state-action pairs are initialized with an artificially elevated value ($Q_0 = 20.0$ or $Q_0 = 30.0$).
* **Exploration Drive**: This initialization creates an inherent, variance-free curiosity mechanism. The agent is mathematically driven to explore unvisited trajectories via negative TD-error gradients, eliminating the need for rigid $\epsilon$-greedy decay curves during training phases.

---

##  Core Infrastructure Features

### Asynchronous Runtime Persistence Engine

To maintain training continuity across independent runs or long tournament phases, the reinforcement learning agents feature an automated, binary state serialization pipeline:

* Uses high-velocity binary serialization protocols (`pickle`) to back up internal tabular data.
* Integrates directly into the Python runtime interpreter using native `atexit` registries. This guarantees that dynamically updating tabular structures are safely saved to disk upon execution termination without manual checkpoint commands.

---

##  Comparative Paradigm Analysis

| Algorithmic Agent | State Vector Type | Reward Signal Paradigm | Exploration Engine | Multi-Phase Companion Handling |
| --- | --- | --- | --- | --- |
| **Exact Q-Learning** (`q_learning_exact`) | Permutation-Invariant Sorted Tuples | Banner Delta Multiplier ($\times 10$) | $\epsilon$-Greedy Strategy (**0.15**) | Random Sample Selection Loop |
| **Compact Q-Learning** (`q_learning_compact`) | 3D Sparse Aggregation | Pure Environmental Unshaped | Optimistic Initial Value ($Q_0 = 20.0$) | Random Trajectory Sampling |
| **Hybrid Q-Learning** (`q_learning_hybrid`) | 6D Topographic Projection | Shaped Multi-Tiered Rewards | Optimistic Value Gradient ($Q_0 = 30.0$) | Forward Look-Ahead Evaluation |
| **Genetic Heuristic** (`genetic_heuristic`) | Real-Valued 7-Gene Chromosome | Scaled Feature Utility | Uniform Stochastic Mutation (**0.1**) | Spatial Flexibility Metric |
| **Evolutionary Tree** (`generic_offline_training`) | Linear Parameter Weight Matrix | Deterministic Structural Fitness | Generational Evolutionary Search (**0.15**) | Exhaustive Deterministic Tree |

---

##  Installation & Execution

### Prerequisites

* Python 3.10+
* NumPy
* Pygame

### Repository Setup

```bash
git clone https://github.com/mehrsamiz/Multi-Agent-boardgame-RL.git
cd Multi-Agent-boardgame-RL
```

## Head-to-head benchmark

From the repository root, run `python benchmark_agents.py --boards 1 --json smoke.json`
to test all six agents. The benchmark runs without Pygame. Install NumPy to include
the hybrid agent. The online genetic agent evolves weights on each turn and takes
longer to evaluate. Use `--agent` more than once to select a subset.

For every matchup, the benchmark plays each seeded board twice and swaps who goes
first. It reports wins, draws, losses, banner margin, decision time, invalid moves,
and forfeits. Score rate gives one point for a win and half a point for a draw.
The per-matchup 95% confidence interval treats the two games on each board as a pair.
`--json` saves the game records, seeds, policy settings, and checkpoint fingerprints.

The benchmark freezes Q-tables and sets epsilon to zero. It automatically loads
`q_table.pkl` for Exact, `q_learning_table.pkl` for Compact, and
`data/ga_weights.json` for the offline evolutionary agent when those files exist.
Use `--checkpoint LABEL=FILE` to select a checkpoint, including for Hybrid.
`--agent LABEL=MODULE` lets you compare two configurations of the same module.
Use `--untrained LABEL` to force empty Q-tables or default offline weights for that
label, and `--require-checkpoints` to reject missing checkpoints or empty Q-tables
for every other checkpoint-capable policy. When `assets/characters.json` is
absent, the benchmark reconstructs the deck from the checked-in card roster.

The default interval uses the Hoeffding bound. `--ci bootstrap` uses 5,000
resamples of the paired board scores for an approximate 95% percentile interval.
If all paired scores are identical, it uses the Hoeffding bound to avoid a
zero-width interval. The report records the interval method for each matchup.

### Untrained baseline results

Seed 42 generated 100 boards per matchup, for 2,000 games across five agents.
The Q-tables were empty and the offline agent used its built-in defaults. Scores
and intervals are for the first agent in each row. All games finished without a
forfeit.

| Agent | Opponent | Wins–draws–losses | Score | 95% paired Hoeffding interval |
| --- | --- | ---: | ---: | ---: |
| Random | Exact | 97–0–103 | 48.5% | 34.9–62.1% |
| Random | Compact | 76–0–124 | 38.0% | 24.4–51.6% |
| Random | Hybrid | 76–0–124 | 38.0% | 24.4–51.6% |
| Random | Offline defaults | 146–0–54 | 73.0% | 59.4–86.6% |
| Exact | Compact | 86–0–114 | 43.0% | 29.4–56.6% |
| Exact | Hybrid | 86–0–114 | 43.0% | 29.4–56.6% |
| Exact | Offline defaults | 152–0–48 | 76.0% | 62.4–89.6% |
| Compact | Hybrid | 100–0–100 | 50.0% | 36.4–63.6% |
| Compact | Offline defaults | 194–0–6 | 97.0% | 83.4–100.0% |
| Hybrid | Offline defaults | 194–0–6 | 97.0% | 83.4–100.0% |

With empty tables and epsilon set to zero, Compact and Hybrid both give every
candidate the same score within their own policy and choose the first candidate
in the shared ordering. Their identical results reflect this tie-break rule.

```bash
python benchmark_agents.py --boards 100 --seed 42 \
  --agent random_agent \
  --agent agents.q_learning_exact \
  --agent agents.q_learning_compact \
  --agent agents.q_learning_hybrid \
  --agent agents.generic_offline_training \
  --untrained agents.q_learning_exact \
  --untrained agents.q_learning_compact \
  --untrained agents.q_learning_hybrid \
  --untrained agents.generic_offline_training \
  --json baseline-results.json
```

### Phase 1 baseline

`phase1_minimax` uses `my_agent.py` from the original Phase 1 project for board
moves. `phase1_heuristic` uses the same source's stage-dependent evaluator for
one-ply move selection. Both use the seeded Random policy for companion choices
because the Phase 1 board-move interface has no companion inputs. The JSON
report records the Phase 1 source hash.

```bash
git clone https://github.com/mehrsamiz/AI-minimax-game-agent.git ../AI-minimax-game-agent
git -C ../AI-minimax-game-agent checkout --detach 7affb4368f6ec6a038d5f1af1a3c39f7418e9166
```

### Supplied offline checkpoint results

This run used seed 42 and 500 mirrored boards per matchup, for 6,000 games.
All games finished without a forfeit. Scores and intervals are for the first
agent in each row. The supplied weights have unverified training provenance.
[Offline checkpoint](checkpoints/offline-supplied.json)

| Agent | Opponent | Wins–draws–losses | Score | 95% paired bootstrap interval |
| --- | --- | ---: | ---: | ---: |
| Offline supplied | Offline defaults | 468–0–532 | 46.8% | 45.1–48.4% |
| Offline supplied | Random | 278–0–722 | 27.8% | 25.0–30.7% |
| Offline supplied | Phase 1 heuristic | 205–0–795 | 20.5% | 18.0–23.2% |
| Offline defaults | Random | 281–0–719 | 28.1% | 25.4–30.8% |
| Offline defaults | Phase 1 heuristic | 203–0–797 | 20.3% | 17.7–22.9% |
| Phase 1 heuristic | Random | 697–0–303 | 69.7% | 66.8–72.5% |

```bash
python benchmark_agents.py --boards 500 --seed 42 --ci bootstrap --require-checkpoints \
  --agent Offline-supplied=agents.generic_offline_training \
  --checkpoint Offline-supplied=checkpoints/offline-supplied.json \
  --agent Offline-default=agents.generic_offline_training --untrained Offline-default \
  --agent random_agent --agent Phase1-heuristic=phase1_heuristic \
  --phase1-agent ../AI-minimax-game-agent/my_agent.py --json offline-results.json
```

### Comparing saved Q-tables

Trained Q-learning results are pending the original checkpoints. Use labelled
policies to compare a saved table directly with that agent's empty table. For
example, with the original Hybrid file available as `hybrid.pkl`, run the
following on an evaluation seed held out from training.

```bash
python benchmark_agents.py --boards 500 --seed 42 --ci bootstrap --require-checkpoints \
  --agent Hybrid-saved=agents.q_learning_hybrid --checkpoint Hybrid-saved=hybrid.pkl \
  --agent Hybrid-empty=agents.q_learning_hybrid --untrained Hybrid-empty \
  --agent random_agent --agent Phase1=phase1_heuristic \
  --phase1-agent ../AI-minimax-game-agent/my_agent.py --json hybrid-results.json
```
