# Head-to-head benchmark

The original course-agent runs and the trained follow-up use different policy implementations. The trained follow-up has its own evaluator, saved checkpoints, and training curves. [Trained results](#trained-phase-2-results)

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

### Trained Phase 2 results

The follow-up evaluated fresh checkpoints on 500 held-out mirrored boards per matchup. Scores below give the first agent’s score rate and paired 95% bootstrap interval. Use the follow-up runner for these checkpoints.

| Trained agent | Opponent | Score | 95% CI |
| --- | --- | ---: | ---: |
| Exact | Random | 49.3% | 46.3%–52.4% |
| Compact | Random | 68.1% | 65.2%–71.0% |
| Hybrid | Random | 68.0% | 65.1%–70.8% |
| Offline evolution | Same evaluator with default weights | 54.7% | 51.6%–57.7% |
| Offline evolution | Phase 1 hand-tuned heuristic | 63.5% | 60.6%–66.4% |

[Full trained results and commands](../experiments/phase2/README.md#reference-run-results) · [Release checkpoints](https://github.com/mehrsamiz/Multi-Agent-boardgame-RL/releases/tag/phase2-reference-v1)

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
[Offline checkpoint](../checkpoints/offline-supplied.json)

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

This benchmark section covers the original agents. Fresh training runs are in the [Phase 2 experiment](../experiments/phase2/README.md). Use labelled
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
