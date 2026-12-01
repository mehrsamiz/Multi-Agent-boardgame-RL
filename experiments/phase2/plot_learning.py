"""Draw training curves from a Phase 2 run directory."""

import argparse
import json
from hashlib import sha256
from itertools import accumulate
from pathlib import Path

from .__main__ import AGENTS, REPO


def load_history(run_dir, agent):
    path = run_dir / f"{agent}-training.json"
    history = json.loads(path.read_text(encoding="utf-8"))
    checkpoint = run_dir / f"{agent}.json"
    if sha256(checkpoint.read_bytes()).hexdigest() != history["checkpoint_sha256"]:
        raise ValueError(f"{path.name} does not match {checkpoint.name}")
    return history["values"]


def rolling_mean(values, window):
    window = min(window, len(values))
    cumulative = list(accumulate(values, initial=0.0))
    episodes = range(window, len(values) + 1)
    return episodes, [(cumulative[i] - cumulative[i - window]) / window for i in episodes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=REPO / "experiments" / "phase2" / "runs" / "default")
    parser.add_argument("--output", type=Path, help="figure path; defaults to learning-curves.png in the run directory")
    parser.add_argument("--window", type=int, default=200, help="episodes per trailing sample mean")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")

    histories = {name: load_history(args.run_dir, name) for name in AGENTS
                 if (args.run_dir / f"{name}-training.json").is_file()}
    if not histories:
        parser.error("no training histories found; run the trainer first")

    # Plotting is optional. Training and evaluation use the standard library.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    offline = histories.pop("offline", None)
    panels = int(bool(histories)) + int(offline is not None)
    fig, grid = plt.subplots(panels, 1, figsize=(7.6, 3.0 * panels + 0.5), squeeze=False, layout="constrained")
    axes = iter(grid[:, 0])
    if histories:
        ax = next(axes)
        styles = {"exact": ("#00689D", "-"), "compact": ("#B54C00", "--"), "hybrid": ("#177A55", "-.")}
        for name, values in histories.items():
            episodes, average = rolling_mean(values, args.window)
            color, linestyle = styles[name]
            window = min(args.window, len(values))
            ax.plot(episodes, average, label=f"{name.capitalize()} ({window}-game mean)", color=color, linestyle=linestyle)
        ax.axhline(0, color="#A0A8AE", linewidth=0.8, zorder=0)
        ax.set(title="Q-learning against Random", xlabel="Training game", ylabel="Mean episode return")
        ax.legend(frameon=False, loc="best")
    if offline is not None:
        ax = next(axes)
        ax.plot(range(1, len(offline) + 1), offline, "o-", color="#653F88", linewidth=1.6)
        ax.set(title="Offline evolution against Random", xlabel="Generation", ylabel="Best training score", ylim=(0, 1.03))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    for ax in grid[:, 0]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#DCE1E5", linewidth=0.6)
        ax.set_axisbelow(True)
    output = args.output or args.run_dir / "learning-curves.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Training curves written to {output}")


if __name__ == "__main__":
    main()
