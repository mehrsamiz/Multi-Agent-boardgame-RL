"""Run mirrored, headless matches with the repository's game rules and agents."""

import argparse
import atexit
import importlib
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
from statistics import mean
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


def load_agent(name, checkpoint):
    # Persistent agents automatically load on import and register a save hook.
    if Q_FILES.get(name):
        with TemporaryDirectory() as temp, temporary_cwd(temp), redirect_stdout(StringIO()):
            module = importlib.import_module(name)
        atexit.unregister(module.save_q_table)
    else:
        module = importlib.import_module(name)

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


def interval(paired_scores):
    if len(paired_scores) < 2:
        return None
    # Hoeffding's bound treats each independently generated board as one
    # observation in [0, 1]. The two mirrored games are paired within a board.
    center = mean(paired_scores)
    radius = sqrt(log(2 / 0.05) / (2 * len(paired_scores)))
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(games, name, paired=True):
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
    if paired:
        paired_scores = [mean(scores[i:i + 2]) for i in range(0, len(scores), 2)]
        summary["score_rate_ci95"] = interval(paired_scores)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Without --agent, includes all six agents. The online genetic agent is slow. "
        "Q-tables are evaluated greedily with learning disabled and use an empty table if a checkpoint is missing."
    ))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent,
                        help="repository root, defaults to the directory containing this script")
    parser.add_argument("--boards", type=int, default=10, help="boards per matchup, each played twice")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agent", action="append", choices=AGENTS, help="repeat to select a subset")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="MODULE=FILE",
                        help="Q-table pickle or offline heuristic JSON, repeat for each agent")
    parser.add_argument("--json", type=Path, help="write a full report with one record per game")
    args = parser.parse_args()
    names = args.agent or AGENTS
    if args.boards < 1 or len(names) < 2 or len(set(names)) != len(names):
        parser.error("choose at least two distinct agents and at least one board")

    repo = args.repo.resolve()
    if not (repo / "main.py").is_file():
        parser.error("specify a repository root containing main.py with --repo")
    checkpoints = {}
    for spec in args.checkpoint:
        name, sep, filename = spec.partition("=")
        if not sep or name not in names or name not in (*Q_FILES, OFFLINE_AGENT) or name in checkpoints:
            parser.error(f"invalid or duplicate checkpoint specification {spec!r}")
        checkpoint = Path(filename).resolve()
        if not checkpoint.is_file():
            parser.error(f"checkpoint file does not exist: {checkpoint}")
        checkpoints[name] = checkpoint

    manifest = repo / "assets" / "characters.json"
    defaults = {**Q_FILES, OFFLINE_AGENT: OFFLINE_WEIGHTS}
    if args.json:
        protected = {manifest, *checkpoints.values(), *(repo / path for path in defaults.values() if path)}
        if args.json.resolve() in {path.resolve() for path in protected}:
            parser.error("choose a report path that differs from the manifest and checkpoint paths")

    # main imports graphics eagerly. The game functions below never call it.
    sys.path.insert(0, str(repo))
    with patch.dict(sys.modules, {"pygraphics": ModuleType("pygraphics")}):
        engine = importlib.import_module("main")
    # patch.dict restores the module cache, so retain the imported public game module.
    sys.modules["main"] = engine
    agents, policies = {}, {}
    with temporary_cwd(repo):
        for name in names:
            default = defaults.get(name)
            checkpoint = checkpoints.get(name) or (repo / default if default else None)
            if checkpoint is not None and not checkpoint.exists():
                checkpoint = None
            agents[name], policies[name] = load_agent(name, checkpoint)
            print(f"{name}: {policies[name]['policy']}"
                  + (f" ({policies[name]['q_entries']} entries)" if name in Q_FILES else ""), flush=True)

    source = "repository manifest" if manifest.is_file() else "deck reconstructed from tracked card assets"
    print(f"\n{args.boards} boards per matchup, two seat assignments each. Deck: {source}.", flush=True)
    rng = random.Random(args.seed)
    seeds = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(args.boards)]
    boards = [starting_board(engine, manifest, board_seed) for board_seed, _ in seeds]
    matchups = []
    for a, b in combinations(names, 2):
        print(f"Running {a} vs {b} ...", flush=True)
        games = []
        for (board_seed, move_seed), board in zip(seeds, boards):
            for seats in ((a, b), (b, a)):
                game = play(engine, board, [agents[name] for name in seats], move_seed)
                games.append(dict(game, seats=seats, board_seed=board_seed, move_seed=move_seed))
        scores = {name: summarize(games, name) for name in (a, b)}
        matchups.append(dict(agents=[a, b], scores=scores, games=games))
        result = scores[a]
        ci = result["score_rate_ci95"]
        ci_text = f" (95% CI {ci[0]:.1%} to {ci[1]:.1%})" if ci else ""
        print(f"{a} vs {b} | {result['wins']}-{result['draws']}-{result['losses']} W-D-L"
              f" | {result['score_rate']:.1%}{ci_text} | mean banner margin {result['mean_banner_margin']}"
              f" | forfeits {result['forfeits']}-{scores[b]['forfeits']}", flush=True)

    print("\nStandings (score = wins + half of draws)")
    standings = []
    for name in names:
        games = [g for matchup in matchups if name in matchup["agents"] for g in matchup["games"]]
        # All opponents use the same boards, so only matchup estimates get intervals.
        standings.append(dict(agent=name, **summarize(games, name, paired=False)))
    standings.sort(key=lambda row: -row["score_rate"])
    for row in standings:
        print(f"{row['agent']:35} {row['score_rate']:6.1%}"
              f"  {row['wins']}-{row['draws']}-{row['losses']}"
              f"  forfeits={row['forfeits']}  invalid={row['invalid_moves']}")

    if args.json:
        report = dict(seed=args.seed, boards_per_matchup=args.boards, board_source=source,
                      score_interval="95% Hoeffding interval across paired board scores",
                      policies=policies, standings=standings, matchups=matchups)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
