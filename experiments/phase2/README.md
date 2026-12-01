# Phase 2 training experiment

This follow-up trains Exact, Compact, and Hybrid Q-learning policies and an offline evolutionary policy using the repository’s game rules. Its checkpoint format belongs to this experiment. [Original agent benchmarks](../../docs/benchmark.md)

## Run locally

Use Python 3.10 or later and run these commands from the repository root. The experiment uses the Python standard library.

```bash
python -m experiments.phase2 train
python -m experiments.phase2 evaluate
```

Try a short run first to check your setup. `--run-dir` keeps each experiment’s files together and `--agent` selects a subset. The commands below produce a checkpoint and a report in `experiments/phase2/runs/smoke/`.

```bash
python -m experiments.phase2 train --agent hybrid --episodes 25 --run-dir experiments/phase2/runs/smoke
python -m experiments.phase2 evaluate --agent hybrid --boards 5 --run-dir experiments/phase2/runs/smoke
```

Run any of these commands to train just one of the four agents. The Q-learning agents accept `--episodes`. The offline agent accepts `--generations` and `--fitness-boards`.

```bash
python -m experiments.phase2 train --agent exact
python -m experiments.phase2 train --agent compact
python -m experiments.phase2 train --agent hybrid
python -m experiments.phase2 train --agent offline
```

## Evaluate released checkpoints

Extract `phase2-checkpoints.zip` into `experiments/phase2/runs/reference/`. The release also includes the full per-game JSON report from the evaluation below. These JSON checkpoints belong to `experiments.phase2`. The course-era pickle tables were unavailable. [Phase 2 reference release](https://github.com/mehrsamiz/Multi-Agent-boardgame-RL/releases/tag/phase2-reference-v1)

```bash
python -m experiments.phase2 evaluate --run-dir experiments/phase2/runs/reference
```

Add `--phase1-agent ../AI-minimax-game-agent/my_agent.py` to include the hand-tuned opponent. [Pinned source and setup](../../docs/benchmark.md#phase-1-baseline)

## Training and evaluation

- Exact uses the two sets of owned banners and the move’s board location. Compact uses the two banner counts and whether the candidate move gains a banner. Hybrid adds six move and board features. Compact and Hybrid identify candidate actions by house and cards captured.
- The three Q-learning agents use the actual change in net banners between their board decisions, including the opponent’s response, plus a bonus or penalty for the official game outcome. They train for 3,000 games each against Random, alternating seats. The offline policy optimizes six heuristic weights over eight generations using mirrored games against Random and official wins as fitness.
- All four policies learn board moves. They use the seeded Random strategy for companion choices, so opponent comparisons use the same companion strategy.
- Evaluation freezes the Q-tables and disables epsilon exploration. Checkpoints play each other, their empty-table or built-in-weight reference, and Random. Each matchup uses 500 held-out boards with swapped seats. Training uses even board seeds and evaluation uses odd board seeds. The JSON report records every game and checkpoint hash.

Pass `--phase1-agent PATH` to add the historical hand-tuned opponent. Its source revision and setup are in the [benchmark guide](../../docs/benchmark.md#phase-1-baseline).

An empty experiment Q-table assigns the same value to every legal move and breaks ties uniformly, so it makes the same choices as Random with the same move seeds. The offline reference uses the experiment’s corrected evaluator with the original default coefficients.

## Learning curves

Training writes an `*-training.json` file for each agent and records the matching checkpoint hash. For each Q-learning agent, the plot uses a trailing 200-game mean of the sum of rewards in an episode. It shows higher end-of-run than initial mean returns for Compact and Hybrid, with variation throughout training. The offline panel plots the best candidate’s training score on each generation’s sampled boards.

```bash
python -m pip install matplotlib
python -m experiments.phase2.plot_learning
```

Use `--run-dir experiments/phase2/runs/reference` to plot the released histories. [Reference figure](../../docs/learning-curves.png)

## Reference run results

To reproduce the reference run by training fresh checkpoints, use the defaults and evaluate with the pinned Phase 1 source.

```bash
python -m experiments.phase2 train
python -m experiments.phase2 evaluate --phase1-agent ../AI-minimax-game-agent/my_agent.py
```

Run with Python 3.12.14, training seed `20251201`, and evaluation seed
`20251202`. Each matchup used 500 mirrored boards, for 18,000 games across
18 matchups. All games finished without a forfeit. Scores are for the first
agent in each row. Intervals use a paired bootstrap over board scores.

| Trained agent | Opponent | Wins–draws–losses | Score | 95% CI |
| --- | --- | ---: | ---: | ---: |
| Exact | Exact empty | 493–0–507 | 49.3% | 46.3%–52.4% |
| Exact | Random | 493–0–507 | 49.3% | 46.3%–52.4% |
| Exact | Phase 1 heuristic | 345–0–655 | 34.5% | 31.6%–37.5% |
| Compact | Compact empty | 681–0–319 | 68.1% | 65.2%–71.0% |
| Compact | Random | 681–0–319 | 68.1% | 65.2%–71.0% |
| Compact | Phase 1 heuristic | 486–0–514 | 48.6% | 45.5%–51.8% |
| Hybrid | Hybrid empty | 680–0–320 | 68.0% | 65.1%–70.8% |
| Hybrid | Random | 680–0–320 | 68.0% | 65.1%–70.8% |
| Hybrid | Phase 1 heuristic | 470–0–530 | 47.0% | 43.8%–50.0% |
| Offline | Offline defaults | 547–0–453 | 54.7% | 51.6%–57.7% |
| Offline | Random | 834–0–166 | 83.4% | 81.2%–85.4% |
| Offline | Phase 1 heuristic | 635–0–365 | 63.5% | 60.6%–66.4% |
| Exact | Compact trained | 310–0–690 | 31.0% | 28.1%–33.9% |
| Exact | Hybrid trained | 301–0–699 | 30.1% | 27.3%–33.0% |
| Exact | Offline trained | 182–0–818 | 18.2% | 16.0%–20.5% |
| Compact | Hybrid trained | 492–0–508 | 49.2% | 46.0%–52.2% |
| Compact | Offline trained | 211–0–789 | 21.1% | 18.5%–23.9% |
| Hybrid | Offline trained | 176–0–824 | 17.6% | 15.2%–20.1% |
