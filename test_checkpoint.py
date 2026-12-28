"""Persistence and independent greedy evaluation tests."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from checkpoint import load_checkpoint, save_checkpoint
from episode_runner import run_episode
from evaluate_q_learning import evaluate
from gridworld import Action, GridWorld
from q_learning_agent import GreedyPolicy, QLearningAgent


class CheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "nested" / "policy.json"
        self.world = GridWorld(3, 4, (1, 0), (2, 3), [(0, 1)], max_steps=15,
                               goal_reward=3.25, movement_reward=-0.125)
        self.agent = QLearningAgent(42, learning_rate=0.3, discount_factor=0.85,
                                    epsilon=0.8, epsilon_decay=0.9, min_epsilon=0.2)
        self.agent.decay_epsilon()
        self.agent.q_table[(1, 0), Action.UP] = math.nextafter(1.0, 2.0)
        save_checkpoint(self.path, self.world, self.agent, 1)

    def test_round_trip(self) -> None:
        saved = load_checkpoint(self.path)
        self.assertEqual(saved.world.configuration(), self.world.configuration())
        self.assertEqual(saved.training_episodes, 1)
        self.assertEqual(saved.agent.q_table, self.agent.q_table)
        for field in ("learning_rate", "discount_factor", "epsilon", "initial_epsilon",
                      "epsilon_decay", "min_epsilon", "seed"):
            self.assertEqual(getattr(saved.agent, field), getattr(self.agent, field))

    def test_independent_evaluation(self) -> None:
        policy = GreedyPolicy(self.agent, 19)
        expected = [run_episode(self.world, policy) for _ in range(100)]
        saved = load_checkpoint(self.path)
        self.assertEqual(evaluate(saved, 19, 100), expected)
        self.assertEqual(saved.agent.q_table, self.agent.q_table)

    def test_invalid_files(self) -> None:
        data = json.loads(self.path.read_text())
        for patch in ({"version": 2}, {"environment": None}, {"training_episodes": True},
                      {"q_values": [[[1, 0], "oops", 0]]}, {"hyperparameters": {}},
                      {"q_values": data["q_values"] * 2}, {"q_values": [[[9, 0], "UP", 1]]},
                      {"q_values": [[[1, 0], "UP", float("nan")]]}):
            with self.subTest(patch=patch):
                self.path.write_text(json.dumps(data | patch))
                with self.assertRaisesRegex(ValueError, "Cannot load checkpoint"):
                    load_checkpoint(self.path)
        self.path.write_text("{")
        with self.assertRaisesRegex(ValueError, "Cannot load checkpoint"):
            load_checkpoint(self.path)
