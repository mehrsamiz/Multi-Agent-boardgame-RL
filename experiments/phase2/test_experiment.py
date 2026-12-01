"""Regression checks for training signals and held-out boards."""

import unittest

from benchmark_agents import load_agent, load_engine, play

from .__main__ import HOUSE_SIZES, REPO, board_seeds
from .policies import ALPHA, Q_AGENTS, WIN_BONUS, QPolicy


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = load_engine(REPO)
        cls.opponent, _ = load_agent("random_agent", None)

    def test_terminal_banner_capture_updates_all_encoders(self):
        board = ([self.engine.Card("No House", "Varys", 0), self.engine.Card("Tully", "Edmure", 1)], {})
        for kind in Q_AGENTS:
            with self.subTest(kind=kind):
                learner = QPolicy(self.engine, HOUSE_SIZES, kind, training=True)
                game = play(self.engine, board, (learner, self.opponent), 12)
                self.assertEqual(game["banners"], [1, 0])
                self.assertEqual(learner.finish(game, 0), 1 + WIN_BONUS)
                self.assertIsNone(learner.pending)
                self.assertEqual(learner.episode_return, 0.0)
                self.assertEqual(len(learner.table), 1)
                self.assertAlmostEqual(next(iter(learner.table.values())), ALPHA * (1 + WIN_BONUS))

                frozen = learner.table.copy()
                evaluator = QPolicy(self.engine, HOUSE_SIZES, kind, table=frozen)
                play(self.engine, board, (evaluator, self.opponent), 12)
                self.assertIsNone(evaluator.pending)
                self.assertEqual(frozen, learner.table)

    def test_training_and_evaluation_seeds_are_disjoint(self):
        training = board_seeds(42, 500)
        evaluation = board_seeds(42, 500, evaluation=True)
        self.assertEqual(training, board_seeds(42, 500))
        self.assertTrue({seed for seed, _ in training}.isdisjoint(seed for seed, _ in evaluation))
