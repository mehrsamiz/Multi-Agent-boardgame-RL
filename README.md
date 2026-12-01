# State Abstraction and Policy Learning in Hand of the King

How much board information does a tabular agent need to play well? This project compares three Q-learning representations and an offline evolutionary policy in *Hand of the King*, a two-player strategy game designed by Bruno Cathala. On a 6×6 board, a move changes which cards are reachable and can shift control of a house banner. The project began as a Phase 2 artificial intelligence course project in Winter 2025.

## Trained results

The reference run evaluated fresh checkpoints over **18,000 held-out games**. Each of the 18 matchups used the same 500 starting boards, with each board played twice and the starting player swapped. Wins count as one point and draws as half. The paired 95% bootstrap intervals describe evaluation-board sampling for the fixed checkpoints. Training-seed variation is measured separately.

| Trained agent | Q-table entries | vs. Random | vs. hand-tuned heuristic |
| --- | ---: | ---: | ---: |
| Exact Q-learning | 15,905 | 49.3% (46.3–52.4%) | 34.5% (31.6–37.5%) |
| Compact Q-learning | 631 | 68.1% (65.2–71.0%) | 48.6% (45.5–51.8%) |
| Hybrid Q-learning | 1,765 | 68.0% (65.1–70.8%) | 47.0% (43.8–50.0%) |
| Offline evolutionary policy | — | 83.4% (81.2–85.4%) | **63.5% (60.6–66.4%)** |

Compact used about one third as many table entries as Hybrid and scored 49.2% head-to-head against it (46.0–52.2%). The evolved policy scored 54.7% (51.6–57.7%) against the same evaluator with its default weights. The hand-tuned opponent used one-ply move selection with the evaluation function from the Phase 1 Minimax source. [Full matchup results](experiments/phase2/README.md#reference-run-results) · [Trained checkpoint bundle](checkpoints/phase2-reference.zip)

Across three training seeds, the evolved policy scored 62.9–64.6% against the Phase 1 heuristic. Compact’s head-to-head score against Hybrid ranged from 40.6% to 49.2%. Exact’s scores peaked at 10,000 games in a single 30,000-game training trajectory. [Training-seed and budget checks](experiments/phase2/README.md#sensitivity-checks)

## Experimental design

| Policy | Representation or search |
| --- | --- |
| Exact | Both players’ sets of owned banners, with actions keyed by board location. |
| Compact | Both banner counts and predicted banner gain, with actions keyed by house and capture size. |
| Hybrid | Six tactical features, including predicted banner gain, house security, and whether the move clears a house. Uses the same action keys as Compact. |
| Offline evolutionary | Genetic search over six weights for a one-move lookahead evaluator. |

- **Training.** The Q-learning agents trained exclusively against Random for 3,000 games each, alternating seats and learning from banner margin and the official outcome. The offline genetic algorithm evolved six weights over eight generations with a population of ten, using mirrored games against Random. The original seven-weight, 50-generation heuristic evolved weights during play. [Course-era variants](docs/course-design.md#evolutionary-agents)
- **Evaluation.** Training and evaluation use disjoint board seeds. Evaluation freezes Q-tables and disables epsilon exploration. All four policies use the same seeded strategy for companion choices, so their learned decisions are on board moves.
- **Reproducibility.** The headless runner records per-game outcomes, decision times, invalid moves, forfeits, board and action seeds, and checkpoint hashes. [Training protocol and settings](experiments/phase2/README.md)

## Learning curves

![Moving average of game return for the three Q-learning agents, with a separate plot of best evolutionary training score by generation](docs/learning-curves.png)

Episode return sums the training rewards within a game. The plot uses a trailing 200-game mean for Q-learning. The offline panel reports the best candidate’s score on the training boards for each generation. [Plot command and training histories](experiments/phase2/README.md#learning-curves)

## Play the game

From the repository root, install the graphical dependencies and start a human-versus-Random game. Run `python main.py` for two human players.

```bash
python -m pip install pygame numpy "moviepy<2"
python main.py --player1 human --player2 random_agent
```

## Train and evaluate

Use Python 3.10 or later. From the repository root, run the following in a terminal. The experiment uses the Python standard library.

```bash
python -m experiments.phase2 train
python -m experiments.phase2 evaluate
```

Checkpoints and the evaluation report are written to `experiments/phase2/runs/default/`. Use `train --agent exact`, `train --agent compact`, `train --agent hybrid`, or `train --agent offline` to select one learner. To reproduce the hand-tuned comparison, pass `--phase1-agent PATH` to `evaluate` with the pinned Phase 1 source. [Training commands](experiments/phase2/README.md#run-locally) · [Opponent setup](docs/benchmark.md#phase-1-baseline)

## Further reading

- The original project explanation, including state encodings, reward definitions, and agent architecture. [Course design notes](docs/course-design.md)
- Historical untrained and supplied-checkpoint results, plus the standalone tournament runner. [Benchmark guide](docs/benchmark.md)
- Implementation, commands for individual agents, and the complete follow-up results. [Phase 2 experiment](experiments/phase2/README.md)
