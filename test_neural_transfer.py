"""Regression checks for weights-only adaptation and paired reporting."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from evaluate_adaptation import interaction_epsilon
from evaluate_neural_transfer import METRICS, TARGETS, analyze, digest, evaluate_policy, initialize
from gridworld import GridWorld
from neural_q_network import NeuralQNetwork
from train_conditioned_dqn import LAYOUTS
from train_dqn import train_steps


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fresh_initialization_and_preservation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "source.pt"
            NeuralQNetwork(5, 5, "goal").save(path)
            before = digest(path)
            original = NeuralQNetwork.load(path)
            world = GridWorld(**TARGETS["horizontal"])
            agent = initialize(world, "goal", 1, original)
            self.assertEqual((agent.interactions, agent.updates, agent.epsilon), (0, 0, 1))
            self.assertFalse(agent.replay)
            self.assertFalse(agent.optimizer.state)
            for network in (agent.online, agent.target):
                for src, dst in zip(original.parameters(), network.parameters()):
                    self.assertTrue(torch.equal(src, dst))
                    self.assertNotEqual(src.data_ptr(), dst.data_ptr())
            train_steps(world, agent, 200)
            self.assertTrue(agent.optimizer.state)
            self.assertEqual(before, digest(path))
            restored = NeuralQNetwork.load(path)
            for src, dst in zip(original.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(src, dst))

    def test_target_isolation_and_novelty(self):
        source = NeuralQNetwork(5, 5, "blocked")
        old = [GridWorld(**config).configuration() for config in LAYOUTS.values()]
        for name, config in TARGETS.items():
            if name != "control":
                self.assertNotIn(GridWorld(**config).configuration(), old)
        horizontal = GridWorld(**TARGETS["horizontal"])
        first = initialize(horizontal, "blocked", 0, source)
        train_steps(horizontal, first, 130)
        second = initialize(GridWorld(**TARGETS["vertical"]), "blocked", 0, source)
        self.assertFalse(second.replay)
        self.assertNotEqual(first.states[(0, 1)], second.states[(0, 1)])
        for x, y in zip(second.online.parameters(), source.parameters()):
            self.assertTrue(torch.equal(x, y))

    def test_budgets_and_schedule(self):
        source = NeuralQNetwork(5, 5, "goal")
        for model in (None, source):
            world = GridWorld(obstacles=[(0, 1), (1, 0)], max_steps=71)
            agent = initialize(world, "goal", 0, model)
            for budget in (0, 100, 500):
                train_steps(world, agent, budget - agent.interactions)
                self.assertEqual(agent.interactions, budget)
                self.assertEqual(world.step_count, budget % 71)
                self.assertEqual(agent.epsilon, interaction_epsilon(budget))

    def test_isolated_evaluation_and_seeded_replay(self):
        world = GridWorld(**TARGETS["multiple"])
        first = initialize(world, "blocked", 2)
        twin = initialize(world, "blocked", 2)
        train_steps(world, first, 151)
        rng = torch.get_rng_state()
        for masked in (True, False):
            model = deepcopy(first.online).eval()
            result = evaluate_policy(model, "multiple", 10002, masked)
            self.assertEqual(result, evaluate_policy(model, "multiple", 10002, masked))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        train_steps(world, first, 49)
        train_steps(GridWorld(**TARGETS["multiple"]), twin, 200)
        self.assertEqual(first.replay, twin.replay)
        for x, y in zip(first.online.parameters(), twin.online.parameters()):
            self.assertTrue(torch.equal(x, y))
            torch.testing.assert_close(first.optimizer.state[x], twin.optimizer.state[y])

    def test_shared_scratch_aggregation(self):
        rows = []
        for seed in range(3):
            for source in (None, 0, 1, 2):
                value = float(seed == 0) if source is None else float(source == 0)
                rows.append(dict(encoder="goal", target="control", condition="greedy",
                                 group="scratch" if source is None else "warm", source=source,
                                 seed=seed, budget=100, epsilon=0.9, loss=None,
                                 **dict.fromkeys(METRICS, value)))
        data = analyze(rows)
        self.assertEqual(len(data["paired"]), 9)
        self.assertEqual(len(data["by_seed"]), 6)
        self.assertEqual(len(data["first_perfect"]), 12)
        self.assertAlmostEqual(data["transfer"][0]["success"], 0)
        self.assertAlmostEqual(data["transfer"][0]["success_sd"], 1 / 3 ** 0.5)
        with self.assertRaises(ValueError):
            analyze(rows + [rows[0]])
