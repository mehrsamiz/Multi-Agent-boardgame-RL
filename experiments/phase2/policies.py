"""Board-move policies for the new Phase 2 experiment."""

import random
from collections import Counter
from copy import copy
from dataclasses import dataclass

from random_agent import get_move as random_move


ALPHA = 0.15
GAMMA = 0.95
WIN_BONUS = 2.0
Q_AGENTS = ("exact", "compact", "hybrid")


def owned_banners(player):
    return tuple(sorted(house for house, owned in player.get_banners().items() if owned))


def copy_player(player):
    clone = copy(player)
    clone.cards = {house: cards.copy() for house, cards in player.get_cards().items()}
    clone.banners = player.get_banners().copy()
    return clone


@dataclass(frozen=True)
class Projection:
    move: int
    house: str
    captured: int
    banner_gain: int
    margin_gain: int
    secure: bool
    opponent_cards: int
    remaining: tuple
    winning: int


def project_moves(engine, cards, active, opponent, moves):
    own_before = sum(active.get_banners().values())
    opp_before = sum(opponent.get_banners().values())
    # A board move changes Varys's location and removes cards from the list.
    # Captured cards themselves are read-only during this projection.
    varys = next(card for card in cards if card.get_name() == "Varys")
    for move in moves:
        simulated = [copy(varys) if card is varys else card for card in cards]
        own, opp = copy_player(active), copy_player(opponent)
        house = engine.make_move(simulated, move, own)
        engine.set_banners(own, opp, house, 1)
        left = tuple(card.get_location() for card in simulated if card.get_house() == house)
        after_count = len(own.get_cards()[house])
        opp_count = len(opp.get_cards()[house])
        own_after = sum(own.get_banners().values())
        opp_after = sum(opp.get_banners().values())
        yield Projection(
            move, house, after_count - len(active.get_cards()[house]),
            own_after - own_before, own_after - opp_after - (own_before - opp_before),
            after_count > opp_count + len(left), opp_count, left,
            {1: 1, 2: -1, None: 0}[engine.calculate_winner(own, opp)],
        )


def best_move(scored):
    best = max(score for _, score in scored)
    return random.choice([move for move, score in scored if score == best])


class QPolicy:
    def __init__(self, engine, house_sizes, kind, table=None, training=False):
        self.__name__ = kind
        self.engine = engine
        self.house_sizes = house_sizes
        self.kind = kind
        self.table = {} if table is None else table
        self.training = training
        self.epsilon = 0.0
        self.pending = None
        self.episode_return = 0.0

    def candidates(self, cards, active, opponent, companions, own, rival):
        moves = self.engine.get_possible_moves(cards)
        if self.kind == "exact":
            return [(move, (own, rival, move)) for move in moves]

        keys = []
        for item in project_moves(self.engine, cards, active, opponent, moves):
            if self.kind == "compact":
                features = (len(own), len(rival), int(item.banner_gain > 0))
            else:
                features = (item.banner_gain, int(item.secure), item.opponent_cards,
                            self.house_sizes[item.house], len(own) - len(rival),
                            int(bool(companions) and not item.remaining))
            keys.append((item.move, (*features, item.house, item.captured)))
        return keys

    def observe(self, margin, next_value=0.0, outcome=0):
        if self.pending is None:
            return
        key, previous_margin = self.pending
        old = self.table.get(key, 0.0)
        reward = margin - previous_margin + WIN_BONUS * outcome
        self.episode_return += reward
        self.table[key] = old + ALPHA * (reward + GAMMA * next_value - old)

    def finish(self, game, seat):
        banners = game["banners"]
        outcome = 0 if game["winner"] is None else (1 if game["winner"] == seat else -1)
        self.observe(banners[seat] - banners[1 - seat], outcome=outcome)
        self.pending = None
        total = self.episode_return
        self.episode_return = 0.0
        return total

    def get_move(self, cards, active, opponent, companions, choose_companion):
        if choose_companion:
            return random_move(cards, active, opponent, companions, True)

        own, rival = owned_banners(active), owned_banners(opponent)
        candidates = self.candidates(cards, active, opponent, companions, own, rival)
        if not candidates:
            return None
        margin = len(own) - len(rival)
        if self.training:
            self.observe(margin, max(self.table.get(key, 0.0) for _, key in candidates))
        if self.epsilon and random.random() < self.epsilon:
            move, key = random.choice(candidates)
        else:
            move = best_move([(move, self.table.get(key, 0.0)) for move, key in candidates])
            key = next(key for option, key in candidates if option == move)
        if self.training:
            self.pending = key, margin
        return move


class OfflinePolicy:
    __name__ = "offline"

    def __init__(self, engine, house_sizes, weights):
        self.engine = engine
        self.house_sizes = house_sizes
        self.weights = weights

    def get_move(self, cards, active, opponent, companions, choose_companion):
        if choose_companion:
            return random_move(cards, active, opponent, companions, True)

        scored = []
        moves = self.engine.get_possible_moves(cards)
        for item in project_moves(self.engine, cards, active, opponent, moves):
            remaining = item.remaining
            row_density = Counter(position // 6 for position in remaining)
            column_density = Counter(position % 6 for position in remaining)
            concentration = max((*row_density.values(), *column_density.values()), default=0) / (len(remaining) or 1)
            features = dict(
                banner_gain=item.margin_gain,
                house_priority=self.house_sizes[item.house] / 8,
                secure_banner=float(item.secure),
                opp_house=item.opponent_cards / 8,
                house_loc=concentration,
                winning_state=item.winning,
            )
            scored.append((item.move, sum(self.weights[name] * value for name, value in features.items())))
        return best_move(scored) if scored else None
