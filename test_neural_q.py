"""Supervised Q-value approximation tests."""

import tempfile
import unittest
from pathlib import Path

import torch

from checkpoint import Checkpoint
from gridworld import Action, GridWorld
from neural_q_network import ACTIONS, NeuralAgent, NeuralQNetwork
from q_learning_agent import QLearningAgent
from train_neural_q import fit, targets


class NeuralTests(unittest.TestCase):
    def test_coordinates_and_shape(self) -> None:
        model = NeuralQNetwork(3, 5)
        self.assertEqual(model.encode((1, 4)).tolist(), [0.5, 1.0])
        self.assertEqual(NeuralQNetwork(1, 1).encode((0, 0)).tolist(), [0, 0])
        self.assertEqual(model(torch.zeros(7, 2)).shape, (7, 4))

    def test_actions_and_ties(self) -> None:
        self.assertEqual(ACTIONS, (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT))
        model = NeuralQNetwork(5, 5)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.layers[-1].bias.copy_(torch.tensor([-3., -1., -2., -1.]))
        first, second = NeuralAgent(model, 5), NeuralAgent(model, 5)
        choices = [first.select_action((0, 0)) for _ in range(50)]
        self.assertEqual(choices, [second.select_action((0, 0)) for _ in choices])
        self.assertEqual(set(choices), {Action.DOWN, Action.RIGHT})

    def test_sparse_targets(self) -> None:
        source = QLearningAgent(0)
        source.q_table[(0, 0), Action.LEFT] = 0.0
        world = GridWorld(1, 3, obstacles=[(0, 1)])
        positions, observed, missing = targets(Checkpoint(world, source, 1))
        self.assertEqual(positions, [(0, 0)])
        self.assertEqual(observed, [((0, 0), 2, 0.0)])
        self.assertEqual(len(missing), 3)
        self.assertEqual(len(source.q_table), 1)

    def test_seeded_learning(self) -> None:
        losses = []
        for _ in range(2):
            torch.manual_seed(7)
            model = NeuralQNetwork(2, 2)
            losses.append(fit(model, [((0, 0), 0, -2.), ((0, 1), 3, 5.)], epochs=100))
        self.assertEqual(losses[0], losses[1])
        initial, final = losses[0]
        self.assertLess(final, initial * 0.01)

    def test_round_trip(self) -> None:
        model = NeuralQNetwork(3, 7)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.pt"
            model.save(path)
            loaded = NeuralQNetwork.load(path)
        self.assertEqual((loaded.rows, loaded.columns), (3, 7))
        self.assertTrue(torch.equal(model(model.encode((2, 4))), loaded(loaded.encode((2, 4)))))
