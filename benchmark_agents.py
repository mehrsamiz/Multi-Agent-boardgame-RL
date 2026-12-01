"""Run mirrored, headless matches with the repository's game rules and agents."""

import argparse
import atexit
import importlib
import importlib.util
import json
import os
import pickle
import random
import sys
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import combinations
from math import log, sqrt
from pathlib import Path
from statistics import mean, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType
from unittest.mock import patch


AGENTS = (
    "random_agent",
    "agents.q_learning_exact",
    "agents.q_learning_compact",
    "agents.q_learning_hybrid",
    "agents.genetic_heuristic",
    "agents.generic_offline_training",
)
Q_FILES = {
    "agents.q_learning_exact": "q_table.pkl",
    "agents.q_learning_compact": "q_learning_table.pkl",
    "agents.q_learning_hybrid": None,
}
OFFLINE_AGENT = "agents.generic_offline_training"
OFFLINE_WEIGHTS = Path("data/ga_weights.json")
CHECKPOINT_FILES = {**Q_FILES, OFFLINE_AGENT: OFFLINE_WEIGHTS}
PHASE1_AGENTS = ("phase1_minimax", "phase1_heuristic")
BOOTSTRAP_REPLICATES = 5_000
HOUSE_CARDS = {
    "Stark": "Arya Bran Catelyn Eddard Lyanna Rickon Robb Sansa",
    "Greyjoy": "Aeron Asha Balon Euron Rodrik Theon Victarion",
    "Lannister": "Cersei Jaime Joffrey Kevan Tyrion Tywin",
    "Targaryen": "Aegon_1 Aerys Daenerys Rhaegar Viserys",
    "Baratheon": "Renly Robert Shireen Stannis",
    "Tyrell": "Garlan Margaery Olenna",
    "Tully": "Edmure Hoster",
    "No House": "Varys",
}
COMPANION_CHOICES = {"Gendry": 0, "Jaqen": 3, "Jon": 1, "Melisandre": 0, "Ramsay": 2, "Sandor": 1}
MAX_ATTEMPTS = 10


class FrozenTable(dict):
    def __setitem__(self, key, value):
        # The current agents update Q_table with item assignments inside get_move.
        pass


class TableUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected object type in Q-table: {module}.{name}")


@contextmanager
def temporary_cwd(path):
    original = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


def load_phase1_agent(name, path):
    content = path.read_bytes()
    source = ModuleType("phase1_source")
    exec(compile(content, str(path), "exec"), vars(source))
    if name == "phase1_minimax":
        board_move = source.get_move
    else:
        def board_move(cards, active, opponent):
            stage = source.determine_game_stage(cards, active, opponent)
            return max(source.get_valid_moves(cards), key=lambda move: source.evaluate_move(
                cards, move, active, opponent, stage
            ))

    random_policy = importlib.import_module("random_agent")
    agent = ModuleType(name)

    def get_move(cards, active, opponent, companions, choose_companion):
        if choose_companion:
            return random_policy.get_move(cards, active, opponent, companions, True)
        return board_move(cards, active, opponent)

    agent.get_move = get_move
    return agent, dict(module=name, policy="Phase 1 Minimax" if name == "phase1_minimax" else "Phase 1 heuristic",
                       source_file=path.name, source_sha256=sha256(content).hexdigest(), companion_policy="random_agent")


def load_agent(name, checkpoint, phase1_path=None):
    if name in PHASE1_AGENTS:
        return load_phase1_agent(name, phase1_path)

    # Give each policy its own globals, even when two policies use the same module.
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    # Import in an empty directory so default files are only loaded through this runner.
    with TemporaryDirectory() as temp, temporary_cwd(temp), redirect_stdout(StringIO()):
        spec.loader.exec_module(module)
    if Q_FILES.get(name):
        atexit.unregister(module.save_q_table)

    metadata = {"module": name, "policy": "repository default"}
    content = checkpoint.read_bytes() if checkpoint else None
    if name in Q_FILES:
        table = TableUnpickler(BytesIO(content)).load() if content is not None else {}
        if not isinstance(table, dict):
            raise ValueError(f"Expected a Q-table dictionary in {checkpoint}")
        module.Q_table = FrozenTable(table)
        module.epsilon = 0.0
        metadata.update(policy="frozen Q-table", q_entries=len(table), epsilon=0.0)
    elif name == OFFLINE_AGENT:
        weights = module.DEFAULT_WEIGHTS
        if content is not None:
            weights = json.loads(content)
            if not isinstance(weights, dict) or not module.DEFAULT_WEIGHTS.keys() <= weights.keys():
                raise ValueError(f"Missing heuristic weights in {checkpoint}")
        module.OPTIMIZED_WEIGHTS = weights
        metadata["policy"] = "checkpoint weights" if checkpoint else "default weights"

    if content is not None:
        metadata.update(checkpoint=str(checkpoint), sha256=sha256(content).hexdigest())
    return module, metadata


def starting_board(engine, manifest, seed):
    rng = random.Random(seed)
    if manifest.is_file():
        # Use the game's exact board generator when the original manifest is present.
        with patch.object(engine, "random", rng):
            return engine.make_board()

    remaining = {house: names.split() for house, names in HOUSE_CARDS.items()}
    cards = []
    for location in range(36):
        house = rng.choice(list(remaining))
        name = rng.choice(remaining[house])
        remaining[house].remove(name)
        if not remaining[house]:
            del remaining[house]
        cards.append(engine.Card(house, name.replace("_", " "), location))
    return cards, {name: {"Choice": count} for name, count in COMPANION_CHOICES.items()}


def valid_companion(engine, cards, companions, move):
    return (
        isinstance(move, (list, tuple)) and bool(move)
        and isinstance(move[0], str)
        and (move[0] != "Jaqen" or (isinstance(move[-1], str) and move[-1] in companions))
        and engine.validate_agent_move(cards, companions, move)
    )


def play(engine, board, agents, seed):
    cards, companions = deepcopy(board)
    players = [engine.Player(agent.__name__) for agent in agents]
    invalid = [0, 0]
    calls = [0, 0]
    decision_seconds = [0.0, 0.0]
    seat_states = [random.Random(seed + seat).getstate() for seat in range(2)]
    seat = 0
    pending_house = None
    while True:
        moves = engine.get_possible_moves(cards)
        if not moves and pending_house is None:
            break

        choose_companion = pending_house is not None
        active, opponent = players[seat], players[1 - seat]
        agent = agents[seat]
        for _ in range(MAX_ATTEMPTS):
            args = deepcopy((cards, active, opponent, companions))
            original_state = random.getstate()
            random.setstate(seat_states[seat])
            started = perf_counter()
            calls[seat] += 1
            try:
                move = agent.get_move(*args, choose_companion)
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
                break
            finally:
                decision_seconds[seat] += perf_counter() - started
                seat_states[seat] = random.getstate()
                random.setstate(original_state)

            valid = (
                valid_companion(engine, cards, companions, move) if choose_companion
                else isinstance(move, int) and not isinstance(move, bool) and move in moves
            )
            if valid:
                failure = None
                break
            invalid[seat] += 1
        else:
            failure = f"{MAX_ATTEMPTS} consecutive invalid moves"

        if failure is not None:
            return dict(winner=1 - seat, forfeited_seat=seat, error=failure,
                        banners=None, invalid=invalid, calls=calls, decision_seconds=decision_seconds)

        if choose_companion:
            del companions[move[0]]
            house = engine.make_companion_move(cards, companions, move, active) or pending_house
            engine.remove_unusable_companion_cards(cards, companions)
            engine.set_banners(*players, house, seat + 1)
            pending_house = None
            if move[0] != "Melisandre":
                seat = 1 - seat
        else:
            house = engine.make_move(cards, move, active)
            engine.remove_unusable_companion_cards(cards, companions)
            engine.set_banners(*players, house, seat + 1)
            if companions and engine.house_card_count(cards, house) == 0:
                pending_house = house
            else:
                seat = 1 - seat

    winner = engine.calculate_winner(*players)
    return dict(winner=None if winner is None else winner - 1, forfeited_seat=None, error=None,
                banners=[sum(p.get_banners().values()) for p in players], invalid=invalid,
                calls=calls, decision_seconds=decision_seconds)


def result_score(game, name):
    winner = game["winner"]
    return 0.5 if winner is None else float(game["seats"][winner] == name)


def interval(paired_scores, method):
    if len(paired_scores) < 2:
        return None, None
    if method == "bootstrap" and len(set(paired_scores)) > 1:
        rng = random.Random(0)
        count = len(paired_scores)
        estimates = [sum(rng.choices(paired_scores, k=count)) / count for _ in range(BOOTSTRAP_REPLICATES)]
        percentiles = quantiles(estimates, n=40, method="inclusive")
        return [percentiles[0], percentiles[-1]], "bootstrap"

    # A bootstrap sample with no variation would give a zero-width interval.
    # Hoeffding's bound treats each independently generated board as one
    # observation in [0, 1]. The two mirrored games are paired within a board.
    center = mean(paired_scores)
    radius = sqrt(log(2 / 0.05) / (2 * len(paired_scores)))
    return [max(0.0, center - radius), min(1.0, center + radius)], "hoeffding"


def summarize(games, name, method):
    scores = [result_score(game, name) for game in games]
    wins = Counter(scores)
    margins = []
    counts = Counter()
    seconds = 0.0
    for game in games:
        seat = game["seats"].index(name)
        if game["banners"] is not None:
            margins.append(game["banners"][seat] - game["banners"][1 - seat])
        counts["forfeits"] += game["forfeited_seat"] == seat
        counts["invalid_moves"] += game["invalid"][seat]
        counts["calls"] += game["calls"][seat]
        seconds += game["decision_seconds"][seat]
    summary = dict(wins=wins[1], draws=wins[0.5], losses=wins[0], score_rate=mean(scores),
                first_score_rate=mean(result_score(g, name) for g in games if g["seats"][0] == name),
                second_score_rate=mean(result_score(g, name) for g in games if g["seats"][1] == name),
                mean_banner_margin=mean(margins) if margins else None,
                mean_decision_ms=1000 * seconds / counts["calls"] if counts["calls"] else None,
                **counts)
    paired_scores = [mean(scores[i:i + 2]) for i in range(0, len(scores), 2)]
    summary["score_rate_ci95"], summary["score_rate_ci95_method"] = interval(paired_scores, method)
    return summary


def load_engine(repo):
    # main imports graphics eagerly. Headless callers only use its game functions.
    sys.path.insert(0, str(repo))
    with patch.dict(sys.modules, {"pygraphics": ModuleType("pygraphics")}):
        engine = importlib.import_module("main")
    sys.modules["main"] = engine
    return engine


def mirrored_matchup(engine, boards, seeds, agents, method):
    a, b = agents
    games = []
    for (board_seed, move_seed), board in zip(seeds, boards, strict=True):
        for seats in ((a, b), (b, a)):
            game = play(engine, board, [agents[name] for name in seats], move_seed)
            games.append(dict(game, seats=seats, board_seed=board_seed, move_seed=move_seed))
    return dict(agents=[a, b], scores={name: summarize(games, name, method) for name in (a, b)}, games=games)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Without --agent, includes the six repository agents. The online genetic agent is slow. "
        "Q-tables are evaluated greedily with learning disabled."
    ))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent,
                        help="repository root, defaults to the directory containing this script")
    parser.add_argument("--boards", type=int, default=10, help="boards per matchup, each played twice")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agent", action="append", metavar="[LABEL=]MODULE",
                        help=f"repeat to select from {', '.join((*AGENTS, *PHASE1_AGENTS))}")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=FILE",
                        help="Q-table pickle or offline heuristic JSON. The label defaults to the module name.")
    parser.add_argument("--untrained", action="append", default=[], metavar="LABEL",
                        help="ignore saved files and use an empty table or default offline weights for this agent")
    parser.add_argument("--require-checkpoints", action="store_true",
                        help="require saved weights or a nonempty Q-table for every eligible agent without --untrained")
    parser.add_argument("--phase1-agent", type=Path, metavar="FILE",
                        help="path to my_agent.py from the Phase 1 repository for either Phase 1 baseline")
    parser.add_argument("--ci", choices=("hoeffding", "bootstrap"), default="hoeffding",
                        help="95%% interval method across paired board scores (default: %(default)s)")
    parser.add_argument("--json", type=Path, help="write a full report with one record per game")
    args = parser.parse_args()
    modules = {}
    for spec in args.agent or AGENTS:
        label, sep, module = spec.partition("=")
        module = module if sep else label
        if not label.strip() or label in modules or module not in (*AGENTS, *PHASE1_AGENTS):
            parser.error(f"invalid agent or duplicate label {spec!r}")
        modules[label] = module
    if args.boards < 1 or len(modules) < 2:
        parser.error("choose at least two distinct agent labels and at least one board")

    untrained = set(args.untrained)
    for label in untrained:
        if modules.get(label) not in CHECKPOINT_FILES:
            parser.error(f"--untrained requires a selected checkpoint-capable label: {label!r}")
    phase1_path = args.phase1_agent.resolve() if args.phase1_agent else None
    if any(module in PHASE1_AGENTS for module in modules.values()) and not (phase1_path and phase1_path.is_file()):
        parser.error("Phase 1 policies require --phase1-agent pointing to the original my_agent.py")

    repo = args.repo.resolve()
    if not (repo / "main.py").is_file():
        parser.error("specify a repository root containing main.py with --repo")
    supplied = {}
    for spec in args.checkpoint:
        label, sep, filename = spec.partition("=")
        if not sep or modules.get(label) not in CHECKPOINT_FILES or label in supplied or label in untrained:
            parser.error(f"invalid or duplicate checkpoint specification {spec!r}")
        checkpoint = Path(filename).resolve()
        if not checkpoint.is_file():
            parser.error(f"checkpoint file does not exist: {checkpoint}")
        supplied[label] = checkpoint

    checkpoints = {}
    for label, module in modules.items():
        if module not in CHECKPOINT_FILES or label in untrained:
            continue
        default = CHECKPOINT_FILES[module]
        checkpoint = supplied.get(label) or (repo / default if default else None)
        if checkpoint is not None and checkpoint.is_file():
            checkpoints[label] = checkpoint
        elif args.require_checkpoints:
            parser.error(f"missing checkpoint for {label!r}. Supply --checkpoint {label}=FILE.")

    manifest = repo / "assets" / "characters.json"
    if args.json:
        protected = {manifest, *checkpoints.values(), *(repo / path for path in CHECKPOINT_FILES.values() if path)}
        if phase1_path:
            protected.add(phase1_path)
        if args.json.resolve() in {path.resolve() for path in protected}:
            parser.error("choose a report path that differs from the manifest and checkpoint paths")

    engine = load_engine(repo)
    agents, policies = {}, {}
    for label, module in modules.items():
        agents[label], policies[label] = load_agent(module, checkpoints.get(label), phase1_path)
        policy = policies[label]
        if args.require_checkpoints and module in Q_FILES and label not in untrained and not policy["q_entries"]:
            parser.error(f"checkpoint for {label!r} contains an empty Q-table")
        entries = f" ({policy['q_entries']} entries)" if module in Q_FILES else ""
        print(f"{label}: {policy['policy']}{entries}", flush=True)

    source = "repository manifest" if manifest.is_file() else "deck reconstructed from tracked card assets"
    print(f"\n{args.boards} boards per matchup, two seat assignments each. Deck: {source}.", flush=True)
    rng = random.Random(args.seed)
    seeds = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(args.boards)]
    boards = [starting_board(engine, manifest, board_seed) for board_seed, _ in seeds]
    matchups = []
    for a, b in combinations(modules, 2):
        print(f"Running {a} vs {b} ...", flush=True)
        matchup = mirrored_matchup(engine, boards, seeds, {a: agents[a], b: agents[b]}, args.ci)
        matchups.append(matchup)
        scores = matchup["scores"]
        result = scores[a]
        ci = result["score_rate_ci95"]
        ci_text = f" (95% {result['score_rate_ci95_method']} CI {ci[0]:.1%} to {ci[1]:.1%})" if ci else ""
        print(f"{a} vs {b} | {result['wins']}-{result['draws']}-{result['losses']} W-D-L"
              f" | {result['score_rate']:.1%}{ci_text} | mean banner margin {result['mean_banner_margin']}"
              f" | forfeits {result['forfeits']}-{scores[b]['forfeits']}", flush=True)

    if args.json:
        report = dict(seed=args.seed, boards_per_matchup=args.boards, board_source=source,
                      requested_score_interval=args.ci, policies=policies, matchups=matchups)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
