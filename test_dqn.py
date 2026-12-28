"""DQN transition, optimization, isolation and inference checks."""

import tempfile
import unittest
from pathlib import Path

import torch

from dqn_agent import DQNAgent, DQNConfig, Transition
from gridworld import Action, GridWorld, StepResult
from neural_q_network import NeuralAgent, NeuralQNetwork
from train_dqn import evaluate_dqn, train_steps


class DQNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_replay_and_reproducibility(self):
        config = DQNConfig(capacity=6, batch_size=3)
        first, second = DQNAgent(5, config=config), DQNAgent(5, config=config)
        for agent in (first, second):
            train_steps(GridWorld(), agent, 20)
        self.assertEqual(len(first.replay), 6)
        self.assertEqual(first.replay, second.replay)
        self.assertEqual(first.sample(), second.sample())
        self.assertEqual(len(first.sample()), 3)

    def test_targets(self):
        agent = DQNAgent(1)
        for parameter in agent.target.parameters():
            parameter.zero_()
        agent.target.layers[-1].bias.fill_(4)
        batch = [Transition((0, 0), Action.RIGHT, StepResult((0, 1), -1., end, limit))
                 for end, limit in [(True, False), (False, True), (False, False)]]
        targets = agent.targets(batch)
        self.assertFalse(targets.requires_grad)
        torch.testing.assert_close(targets, torch.tensor([-1., 2.8, 2.8]))

    def test_update_and_sync(self):
        agent = DQNAgent(2, config=DQNConfig(sync_interval=2))
        world = GridWorld()
        online = list(agent.online.parameters())
        target = list(agent.target.parameters())
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(online, target)))
        train_steps(world, agent, 127)
        self.assertEqual(agent.updates, 0)
        train_steps(world, agent, 1)
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(online, target)))
        train_steps(world, agent, 4)
        self.assertEqual(agent.updates, 2)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(online, target)))

    def test_budget_and_evaluation_isolation(self):
        agent, twin = DQNAgent(0), DQNAgent(0)
        world = GridWorld(obstacles=[(1, 0), (0, 1)], max_steps=73)
        train_steps(world, agent, 150)
        rng = torch.get_rng_state()
        evaluate_dqn(agent, 10000)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual((agent.interactions, world.step_count), (150, 4))
        train_steps(world, agent, 50)
        train_steps(GridWorld(**world.configuration()), twin, 200)
        self.assertEqual(agent.replay, twin.replay)
        self.assertEqual(agent.actions_rng.getstate(), twin.actions_rng.getstate())
        self.assertEqual(agent.replay_rng.getstate(), twin.replay_rng.getstate())
        for x, y in zip(agent.online.parameters(), twin.online.parameters()):
            self.assertTrue(torch.equal(x, y))
            torch.testing.assert_close(agent.optimizer.state[x], twin.optimizer.state[y])

    def test_round_trip(self):
        agent = DQNAgent(3)
        train_steps(GridWorld(), agent, 140)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dqn.pt"
            agent.online.save(path)
            loaded = NeuralQNetwork.load(path)
        inputs = torch.stack(list(agent.inputs.values()))
        self.assertTrue(torch.equal(agent.online(inputs), loaded(inputs)))
        self.assertEqual(NeuralAgent(agent.online, 7).select_action((0, 0)),
                         NeuralAgent(loaded, 7).select_action((0, 0)))
