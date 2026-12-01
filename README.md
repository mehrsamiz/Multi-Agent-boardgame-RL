# Hand of the King AI — Phase 2

This project compares tabular Q-learning and evolutionary policies for *Hand of the King*, designed by Bruno Cathala. It began as a Phase 2 artificial intelligence course project in Winter 2025.

## Train and evaluate

Open this repository in PyCharm with Python 3.10 or later. Run these commands in the PyCharm terminal from the repository root. The experiment runs headlessly with the Python standard library.

```bash
python -m experiments.phase2 train
python -m experiments.phase2 evaluate
```

Training saves checkpoints, and evaluation plays 500 held-out boards per matchup with the seats swapped. Both commands write to `experiments/phase2/runs/default/`.

## Project guides

- Training settings, PyCharm run configurations, and new results. [Phase 2 experiment](experiments/phase2/README.md)
- Original agent benchmarks and reproduction instructions. [Benchmark guide](docs/benchmark.md)
- Original course architecture and agent descriptions. [Course design notes](docs/course-design.md)
