"""Train and evaluate the Phase 2 follow-up from the repository root."""

import argparse
import json
import random
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmark_agents import (
    HOUSE_CARDS,
    OFFLINE_AGENT,
    load_agent,
    load_engine,
    load_phase1_agent,
    mirrored_matchup,
    play,
    starting_board,
)

from .policies import ALPHA, GAMMA, Q_AGENTS, WIN_BONUS, OfflinePolicy, QPolicy


REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "assets" / "characters.json"
HOUSE_SIZES = {name: len(cards.split()) for name, cards in HOUSE_CARDS.items() if name != "No House"}
AGENTS = (*Q_AGENTS, "offline")
FORMAT_VERSION = 1
TRAIN_SEED = 20251201
EVAL_SEED = 20251202
POPULATION = 10
ELITES = 3


def board_seeds(seed, count, evaluation=False):
    rng = random.Random(seed)
    # Even and odd board seeds define disjoint training and evaluation inputs.
    boards = rng.sample(range(1 << 61), count)
    return [(board * 2 + int(evaluation), rng.getrandbits(64)) for board in boards]


def write_json(path, payload):
    # Replace the target only after a complete checkpoint or report is on disk.
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def training_game(engine, board, learner, opponent, seat, move_seed):
    players = (learner, opponent) if seat == 0 else (opponent, learner)
    game = play(engine, board, players, move_seed)
    if game["forfeited_seat"] is not None:
        raise RuntimeError(f"training game forfeited by seat {game['forfeited_seat']}: {game['error']}")
    return game


def q_checkpoint(learner, episodes, wins):
    return dict(episodes=episodes, alpha=ALPHA, gamma=GAMMA, win_bonus=WIN_BONUS,
                exploration=[0.25, 0.05], wins_during_training=wins, table=list(learner.table.items()))


def save_checkpoint(run_dir, name, seed, trained):
    output = run_dir / f"{name}.json"
    source = "repository manifest" if MANIFEST.is_file() else "reconstructed deck"
    write_json(output, dict(version=FORMAT_VERSION, agent=name, seed=seed, board_source=source, **trained))
    print(f"Checkpoint written to {output}", flush=True)
    return output


def train_q(engine, name, random_policy, args):
    learner = QPolicy(engine, HOUSE_SIZES, name, training=True)
    wins = 0
    returns = []
    schedule = board_seeds(args.seed, args.episodes)
    for index, (board_seed, move_seed) in enumerate(schedule):
        learner.epsilon = max(0.05, 0.25 * (1 - index / args.episodes))
        seat = index % 2
        board = starting_board(engine, MANIFEST, board_seed)
        game = training_game(engine, board, learner, random_policy, seat, move_seed)
        returns.append(learner.finish(game, seat))
        wins += game["winner"] == seat
        episode = index + 1
        if episode % 500 == 0 or episode == args.episodes:
            print(f"{name}: {episode}/{args.episodes} games, {len(learner.table)} entries", flush=True)
        if episode in args.snapshot_at:
            checkpoint = dict(q_checkpoint(learner, episode, wins), exploration_horizon=args.episodes)
            save_checkpoint(args.run_dir / f"snapshot-{episode}", name, args.seed, checkpoint)
    return q_checkpoint(learner, args.episodes, wins), returns


def train_offline(engine, random_policy, defaults, args):
    rng = random.Random(args.seed)
    population = [defaults] + [dict(zip(defaults, (rng.random() for _ in defaults))) for _ in range(POPULATION - 1)]
    schedule = board_seeds(args.seed, args.generations * args.fitness_boards)
    fitness_history = []
    for generation in range(args.generations):
        start = generation * args.fitness_boards
        boards = [(starting_board(engine, MANIFEST, bs), ms) for bs, ms in schedule[start:start + args.fitness_boards]]

        def fitness(weights):
            policy = OfflinePolicy(engine, HOUSE_SIZES, weights)
            points = 0.0
            for board, move_seed in boards:
                for seat in (0, 1):
                    winner = training_game(engine, board, policy, random_policy, seat, move_seed)["winner"]
                    points += 0.5 if winner is None else winner == seat
            return points

        ranked = sorted(((fitness(weights), weights) for weights in population), key=lambda item: -item[0])
        points, best = ranked[0]
        fitness_history.append(points / (2 * args.fitness_boards))
        print(f"offline: generation {generation + 1}/{args.generations}, best training score "
              f"{fitness_history[-1]:.1%}", flush=True)
        elites = [weights for _, weights in ranked[:ELITES]]
        population = elites.copy()
        for _ in range(POPULATION - ELITES):
            a, b = rng.sample(elites, 2)
            child = {key: min(1.0, max(0.0, (a[key] + b[key]) / 2 + rng.gauss(0, 0.12))) for key in defaults}
            population.append(child)
    checkpoint = dict(generations=args.generations, population=POPULATION, fitness_boards=args.fitness_boards, weights=best)
    return checkpoint, fitness_history


def read_policy(engine, run_dir, name):
    path = run_dir / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run train for {name} first.")
    data = path.read_bytes()
    checkpoint = json.loads(data)
    if checkpoint.get("version") != FORMAT_VERSION or checkpoint.get("agent") != name:
        raise ValueError(f"{path} is incompatible with the {name} policy in this experiment")
    metadata = dict(checkpoint=path.name, sha256=sha256(data).hexdigest(), training_seed=checkpoint["seed"],
                    board_source=checkpoint["board_source"])
    if name == "offline":
        return OfflinePolicy(engine, HOUSE_SIZES, checkpoint["weights"]), metadata

    table = {tuple(tuple(item) if isinstance(item, list) else item for item in key): value
             for key, value in checkpoint["table"]}
    if not table:
        raise ValueError(f"{path} contains an empty table")
    return QPolicy(engine, HOUSE_SIZES, name, table=table), dict(metadata, q_entries=len(table), epsilon=0.0)


def evaluate(engine, random_policy, defaults, source, args):
    names = args.agent or AGENTS
    policies = {name: read_policy(engine, args.run_dir, name) for name in names}
    seeds = board_seeds(args.seed, args.boards, evaluation=True)
    boards = [starting_board(engine, MANIFEST, bs) for bs, _ in seeds]
    shared = {"Random": random_policy}
    baselines = {"Random": {"module": "random_agent"}}
    if args.phase1_agent:
        shared["Phase 1 heuristic"], baselines["Phase 1 heuristic"] = load_phase1_agent("phase1_heuristic", args.phase1_agent)

    comparisons = []
    trained = {}
    for name in names:
        policy, metadata = policies[name]
        reference = (OfflinePolicy(engine, HOUSE_SIZES, defaults) if name == "offline"
                     else QPolicy(engine, HOUSE_SIZES, name))
        reference_name = "Offline defaults" if name == "offline" else f"{name.capitalize()} empty"
        baselines[reference_name] = {"policy": "built-in weights" if name == "offline" else "empty Q-table"}
        label = f"{name.capitalize()} trained"
        trained[label] = policy, metadata
        for opponent, opponent_policy in {reference_name: reference, **shared}.items():
            comparisons.append({label: policy, opponent: opponent_policy})
    for a, b in combinations(trained, 2):
        comparisons.append({a: trained[a][0], b: trained[b][0]})

    matchups = []
    for pair in comparisons:
        label, opponent = pair
        matchup = mirrored_matchup(engine, boards, seeds, pair, "bootstrap")
        matchups.append(matchup)
        score = matchup["scores"][label]
        interval = score["score_rate_ci95"]
        ci = f", 95% {score['score_rate_ci95_method']} CI {interval[0]:.1%}–{interval[1]:.1%}" if interval else ""
        print(f"{label} vs {opponent}: {score['score_rate']:.1%}{ci} | forfeits "
              f"{score['forfeits']}–{matchup['scores'][opponent]['forfeits']}", flush=True)

    output = args.run_dir / "evaluation.json"
    write_json(output, dict(version=FORMAT_VERSION, seed=args.seed, boards_per_matchup=args.boards, board_source=source,
                            policies={name: data for name, (_, data) in trained.items()},
                            baselines=baselines, matchups=matchups))
    print(f"Evaluation written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit new checkpoints on training boards")
    test = commands.add_parser("evaluate", help="score saved checkpoints on held-out boards")
    for command, default_seed in ((train, TRAIN_SEED), (test, EVAL_SEED)):
        command.add_argument("--agent", action="append", choices=AGENTS, help="repeat to select agents; default: all four")
        command.add_argument("--run-dir", type=Path, default=REPO / "experiments" / "phase2" / "runs" / "default",
                             help="directory for checkpoints and the evaluation report")
        command.add_argument("--seed", type=int, default=default_seed)
    train.add_argument("--episodes", type=int, default=3000, help="training games per Q-learning agent")
    train.add_argument("--snapshot-at", action="append", type=int, default=[], metavar="EPISODE",
                       help="save an in-progress Q-table in snapshot-EPISODE/; repeat for multiple episodes")
    train.add_argument("--generations", type=int, default=8, help="evolutionary training generations")
    train.add_argument("--fitness-boards", type=int, default=24, help="mirrored boards per evolutionary generation")
    test.add_argument("--boards", type=int, default=500, help="held-out boards per matchup, each played twice")
    test.add_argument("--phase1-agent", type=Path, help="optional Phase 1 my_agent.py for the heuristic opponent")
    args = parser.parse_args()
    if args.agent and len(set(args.agent)) != len(args.agent):
        parser.error("select each agent once")
    for field in ("episodes", "generations", "fitness_boards", "boards"):
        if getattr(args, field, 1) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.command == "train" and any(not 1 <= step <= args.episodes for step in args.snapshot_at):
        parser.error("--snapshot-at must be between 1 and --episodes")
    if getattr(args, "phase1_agent", None) and not args.phase1_agent.is_file():
        parser.error(f"Phase 1 source file does not exist: {args.phase1_agent}")

    engine = load_engine(REPO)
    random_policy, _ = load_agent("random_agent", None)
    original_offline, _ = load_agent(OFFLINE_AGENT, None)
    defaults = original_offline.DEFAULT_WEIGHTS
    source = "repository manifest" if MANIFEST.is_file() else "reconstructed deck"

    if args.command == "evaluate":
        evaluate(engine, random_policy, defaults, source, args)
        return

    for name in args.agent or AGENTS:
        trained, history = (train_offline(engine, random_policy, defaults, args) if name == "offline"
                            else train_q(engine, name, random_policy, args))
        output = save_checkpoint(args.run_dir, name, args.seed, trained)
        metric = "best_training_score" if name == "offline" else "episode_return"
        write_json(args.run_dir / f"{name}-training.json", dict(
            version=FORMAT_VERSION, agent=name, seed=args.seed, metric=metric, values=history,
            checkpoint_sha256=sha256(output.read_bytes()).hexdigest(),
        ))


if __name__ == "__main__":
    main()
