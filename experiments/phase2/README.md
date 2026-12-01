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

## Evaluate archived checkpoints

Extract `checkpoints/phase2-reference.zip` into `experiments/phase2/runs/reference/`. These JSON checkpoints belong to `experiments.phase2`. The course-era pickle tables were unavailable. [Checkpoint bundle and training histories](../../checkpoints/phase2-reference.zip) · [Compressed per-game evaluation JSON](reference-evaluation.json.gz)

```bash
python -m experiments.phase2 evaluate --run-dir experiments/phase2/runs/reference
```

Add `--phase1-agent ../AI-minimax-game-agent/my_agent.py` to include the hand-tuned opponent. [Pinned source and setup](../../docs/benchmark.md#phase-1-baseline)

## Training and evaluation

- Exact uses the two sets of owned banners and the move’s board location. Compact uses the two banner counts and whether the candidate move gains a banner. Hybrid adds six move and board features. Compact and Hybrid identify candidate actions by house and cards captured.
- The three Q-learning agents use the actual change in net banners between their board decisions, including the opponent’s response, plus a bonus or penalty for the official game outcome. They train exclusively against Random for 3,000 games each, alternating seats. The offline policy evolves six weights over eight generations with a population of ten and 24 mirrored training boards per generation. Fitness is the candidate’s score against Random.
- All four policies learn board moves. They use the seeded Random strategy for companion choices, so opponent comparisons use the same companion strategy.
- Evaluation freezes the Q-tables and disables epsilon exploration. Checkpoints play each other, their empty-table or built-in-weight reference, and Random. Each matchup uses 500 held-out boards with swapped seats. Training uses even board seeds and evaluation uses odd board seeds. The JSON report records every game and checkpoint hash.

Pass `--phase1-agent PATH` to add the historical hand-tuned opponent, which chooses board moves with a one-ply application of the Phase 1 Minimax agent’s evaluation function. Its source revision and setup are in the [benchmark guide](../../docs/benchmark.md#phase-1-baseline).

An empty experiment Q-table assigns the same value to every legal move and breaks ties uniformly, so it makes the same choices as Random with the same move seeds. The offline reference uses the experiment’s corrected evaluator with the original default coefficients.

## Learning curves

Training writes an `*-training.json` file for each agent and records the matching checkpoint hash. For each Q-learning agent, the plot uses a trailing 200-game mean of the sum of rewards in an episode. It shows higher end-of-run than initial mean returns for Compact and Hybrid, with variation throughout training. The offline panel plots the best candidate’s training score on each generation’s sampled boards.

```bash
python -m pip install matplotlib
python -m experiments.phase2.plot_learning
```

Use `--run-dir experiments/phase2/runs/reference` to plot the archived histories. [Reference figure](../../docs/learning-curves.png)

## Reference run results

To reproduce the reference run by training fresh checkpoints, use the defaults and evaluate with the pinned Phase 1 source.

```bash
python -m experiments.phase2 train
python -m experiments.phase2 evaluate --phase1-agent ../AI-minimax-game-agent/my_agent.py
```

Run with Python 3.12.14, training seed `20251201`, and evaluation seed
`20251202`. Each matchup used 500 mirrored boards, for 18,000 games across
18 matchups. All games finished without a forfeit. Scores are for the first
agent in each row. The paired bootstrap intervals quantify evaluation-board
sampling for each fixed checkpoint. Training-seed variation is reported separately.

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

## Sensitivity checks

### Training-seed variation

The reference seed `20251201` and two additional training seeds, `20251203` and
`20251204`, used the same training settings. All checkpoints were scored on the
same 500 mirrored boards from evaluation seed `20251202`. The scores across
these three runs describe observed variation under this training setup. The
Q-learning agents trained exclusively against Random. These runs leave the
effect of training against stronger opponents open.

| Trained agent | Opponent | `20251201` | `20251203` | `20251204` | Observed range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exact | Random | 49.3% | 51.2% | 49.3% | 49.3–51.2% |
| Exact | Phase 1 heuristic | 34.5% | 34.2% | 33.3% | 33.3–34.5% |
| Compact | Random | 68.1% | 67.7% | 67.8% | 67.7–68.1% |
| Compact | Phase 1 heuristic | 48.6% | 45.4% | 50.8% | 45.4–50.8% |
| Hybrid | Random | 68.0% | 69.3% | 73.5% | 68.0–73.5% |
| Hybrid | Phase 1 heuristic | 47.0% | 49.5% | 49.9% | 47.0–49.9% |
| Offline evolution | Random | 83.4% | 82.0% | 83.2% | 82.0–83.4% |
| Offline evolution | Phase 1 heuristic | 63.5% | 64.6% | 62.9% | 62.9–64.6% |
| Compact | Hybrid trained | 49.2% | 48.9% | 40.6% | 40.6–49.2% |
| Offline evolution | Offline defaults | 54.7% | 49.4% | 50.6% | 49.4–54.7% |

At seed `20251204`, Compact scored 40.6% against Hybrid, with a paired 95%
evaluation interval of 37.5–43.7%. The near-even reference matchup varied with
training seed.

To reproduce either additional run, set `--seed` for training and keep the
default evaluation seed. Use the same pinned Phase 1 source as the reference run.

```bash
python -m experiments.phase2 train --seed 20251203 --run-dir experiments/phase2/runs/seed-20251203
python -m experiments.phase2 evaluate --run-dir experiments/phase2/runs/seed-20251203 --phase1-agent ../AI-minimax-game-agent/my_agent.py
```

### Exact training budget

The budget check takes checkpoints at 3,000, 10,000, and 30,000 games along one
training trajectory. The snapshots share the training game sequence and the
30,000-game epsilon schedule. The 3,000-game snapshot therefore represents a
different training run from the reference Exact checkpoint. Each snapshot uses
the same 500 mirrored evaluation boards as the reference run.

| Training games | Q-table entries | vs. Random | vs. Phase 1 heuristic |
| ---: | ---: | ---: | ---: |
| 3,000 | 16,259 | 50.4% (47.2–53.6%) | 32.6% (29.7–35.6%) |
| 10,000 | 28,546 | 53.4% (50.3–56.6%) | 36.5% (33.4–39.5%) |
| 30,000 | 41,567 | 50.2% (47.1–53.3%) | 34.2% (31.2–37.1%) |

Both scores peaked at the 10,000-game checkpoint in this trajectory. At 30,000
games the table was larger and the score against Random was close to the
3,000-game result. The cause of Exact’s weaker performance remains open.

```bash
python -m experiments.phase2 train --agent exact --episodes 30000 --snapshot-at 3000 --snapshot-at 10000 --run-dir experiments/phase2/runs/exact-budget
python -m experiments.phase2 evaluate --agent exact --run-dir experiments/phase2/runs/exact-budget/snapshot-3000 --phase1-agent ../AI-minimax-game-agent/my_agent.py
```

For the other checkpoints, set `--run-dir` to `experiments/phase2/runs/exact-budget/snapshot-10000`
and `experiments/phase2/runs/exact-budget`, respectively.
