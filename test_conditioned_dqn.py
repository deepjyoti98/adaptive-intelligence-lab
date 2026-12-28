"""Checks for the fixed-layout observation experiment."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from gridworld import Action, GridWorld
from neural_q_network import NeuralQNetwork, observation
from train_conditioned_dqn import Greedy, HELD_OUT, LAYOUTS, TRAIN, Training, measure


class ConditionedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_features(self):
        world = GridWorld(goal=(0, 4), obstacles=[(0, 1)])
        self.assertEqual(observation(world, (2, 3), "position"), (0.5, 0.75))
        self.assertEqual(observation(world, (2, 3), "goal"), (0.5, 0.75, 0, 1))
        self.assertEqual(observation(world, (0, 0), "blocked"), (0, 0, 0, 1, 1, 0, 1, 1))
        self.assertEqual(observation(world, (4, 4), "blocked")[4:], (0, 1, 0, 1))
        self.assertEqual(observation(GridWorld(goal=(4, 0)), (0, 0), "goal"), (0, 0, 1, 0))

    def test_replay_survives_layout_change(self):
        agent = Training("blocked", 0).agent
        world = GridWorld(goal=(4, 0), obstacles=[(0, 1)])
        agent.bind(world)
        agent.update((0, 0), Action.DOWN, world.step(Action.DOWN))
        agent.bind(GridWorld())
        item = agent.replay[0]
        self.assertEqual(item.state, observation(world, (0, 0), "blocked"))
        self.assertEqual(item.next_state, observation(world, (1, 0), "blocked"))
        self.assertNotEqual(item.next_state, agent.states[(1, 0)])

    def test_split_and_budgets(self):
        self.assertEqual(len(LAYOUTS), 9)
        self.assertEqual(HELD_OUT, {((0, 4), (0, 1)), ((4, 0), (1, 0))})
        self.assertEqual(set(TRAIN), set(LAYOUTS) - HELD_OUT)
        session = Training("goal", 1)
        for n in (0, 1, 137, 1000):
            session.advance_to(n)
            self.assertEqual(session.agent.interactions, n)
            self.assertEqual(sum(session.counts.values()), n)
            self.assertFalse(HELD_OUT.intersection(session.counts))
            self.assertAlmostEqual(session.agent.epsilon, 0.05 ** (n / 18000))

    def test_evaluation_isolated_and_reproducible(self):
        paused = Training("blocked", 2)
        twin = Training("blocked", 2)
        paused.advance_to(159)
        rows = measure(paused.agent.online, 2, 159, paused.counts)
        self.assertEqual(len(rows), 9)
        self.assertEqual(sum(r["split"] == "held-out" for r in rows), 2)
        paused.advance_to(400)
        twin.advance_to(400)
        self.assertEqual(paused.counts, twin.counts)
        self.assertEqual(paused.agent.replay, twin.agent.replay)
        self.assertEqual(paused.world.step_count, twin.world.step_count)
        for x, y in zip(paused.agent.online.parameters(), twin.agent.online.parameters()):
            self.assertTrue(torch.equal(x, y))

    def test_portable_encoder(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "network.pt"
            for encoder in ("position", "goal", "blocked"):
                model = NeuralQNetwork(5, 5, encoder)
                model.save(path)
                restored = NeuralQNetwork.load(path)
                self.assertEqual(restored.encoder, encoder)
                world = GridWorld(goal=(4, 0))
                self.assertEqual(Greedy(model, world, 7).select_action((0, 0)),
                                 Greedy(restored, world, 7).select_action((0, 0)))
