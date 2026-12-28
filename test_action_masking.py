"""Evaluation-only masking and frozen checkpoint regression tests."""

import tempfile
import unittest
from pathlib import Path
from random import Random

import torch

from evaluate_action_masking import MaskedPolicy, digest, ending_period, measure
from gridworld import Action, GridWorld
from neural_q_network import NeuralQNetwork


class MaskTests(unittest.TestCase):
    def test_blocked_maximum_and_no_exit(self):
        model = NeuralQNetwork(5, 5)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.layers[-1].bias.copy_(torch.tensor([10., -3., 7., 12.]))
        world = GridWorld(obstacles=[(0, 1)])
        self.assertEqual(MaskedPolicy(world, 4, model).select_action((0, 0)), Action.DOWN)
        trapped = GridWorld(obstacles=[(0, 1), (1, 0)])
        for network in (model, None):
            action = MaskedPolicy(trapped, 4, network).select_action((0, 0))
            self.assertEqual(action, Action.UP)
            self.assertEqual(trapped.step(action).position, (0, 0))

    def test_valid_ties_and_masked_random(self):
        model = NeuralQNetwork(5, 5)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        rng = Random(42)
        expected = [rng.choice([Action.DOWN, Action.RIGHT]) for _ in range(60)]
        for network in (model, None):
            policy = MaskedPolicy(GridWorld(), 42, network)
            self.assertEqual([policy.select_action((0, 0)) for _ in expected], expected)

    def test_checkpoint_and_evaluation_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            NeuralQNetwork(5, 5, "blocked").save(path)
            before = digest(path)
            model = NeuralQNetwork.load(path)
            weights = [p.detach().clone() for p in model.parameters()]
            rng = torch.get_rng_state()
            for masked in (False, True):
                traces = []
                row = measure(model, 0, ((0, 4), (0, 1)), masked, traces)
                self.assertEqual(row, measure(model, 0, ((0, 4), (0, 1)), masked, []))
                self.assertTrue(traces)
                if masked:
                    self.assertEqual(row["blocked_rate"], 0)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(all(torch.equal(p, q) for p, q in zip(weights, model.parameters())))
            self.assertEqual(digest(path), before)

    def test_repeated_endings(self):
        a, b = (0, 0), (1, 0)
        self.assertEqual(ending_period([a, b, a]), 0)
        self.assertEqual(ending_period([a, b] * 3), 2)
        self.assertEqual(ending_period([a, b, b, b]), 1)
