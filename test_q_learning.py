"""Tests for tabular updates, exploration and the evaluation boundary."""

import random
import unittest
from unittest.mock import patch

from episode_runner import run_episode
from gridworld import Action, GridWorld, StepResult
from q_learning_agent import GreedyPolicy, QLearningAgent
from train_q_learning import train


class QLearningTests(unittest.TestCase):
    def test_updates(self) -> None:
        for terminated, truncated, expected in [
            (False, False, 4.5), (True, False, 3.5), (False, True, 4.5)
        ]:
            with self.subTest(terminated=terminated, truncated=truncated):
                agent = QLearningAgent(learning_rate=0.5, discount_factor=0.25)
                self.assertEqual(agent.q_value((0, 0), Action.RIGHT), 0)
                agent.q_table[(0, 0), Action.RIGHT] = 4
                agent.q_table[(0, 1), Action.DOWN] = 8
                agent.update((0, 0), Action.RIGHT, StepResult((0, 1), 3, terminated, truncated))
                self.assertEqual(agent.q_value((0, 0), Action.RIGHT), expected)

    def test_exploration_and_random_greedy_ties(self) -> None:
        for epsilon, choices in [(1, set(Action)), (0, {Action.LEFT, Action.RIGHT})]:
            agent = QLearningAgent(17, epsilon=epsilon, min_epsilon=0)
            for action in (Action.LEFT, Action.RIGHT):
                agent.q_table[(0, 0), action] = 1
            self.assertEqual({agent.select_action((0, 0)) for _ in range(128)}, choices)

    def test_training_records_decay_and_updates_blocked_steps(self) -> None:
        world = GridWorld(1, 3, obstacles=[(0, 1)], max_steps=2)
        agent = QLearningAgent(0, epsilon_decay=0.5, min_epsilon=0.3)
        with patch.object(agent, "update", wraps=agent.update) as update:
            records = train(world, agent, 4)
        self.assertEqual(update.call_count, 8)
        self.assertEqual([r.epsilon for r in records], [1, 0.5, 0.3, 0.3])
        self.assertTrue(all(r.outcome.truncated and r.outcome.total_reward == -2 for r in records))

    def test_reproducible_training_and_isolated_evaluation(self) -> None:
        state = random.getstate()
        a, b = QLearningAgent(42), QLearningAgent(42)
        self.assertEqual(train(GridWorld(), a, 10), train(GridWorld(), b, 10))
        self.assertEqual(a.q_table, b.q_table)
        policy = GreedyPolicy(a, 7)
        twin = GreedyPolicy(a, 7)
        # Use an unseen position to exercise evaluation ties.
        seq = [policy.select_action((9, 9)) for _ in range(64)]
        self.assertEqual(seq, [twin.select_action((9, 9)) for _ in seq])
        self.assertEqual(set(seq), set(Action))
        for action in Action:
            a.q_table[(0, 0), action] = b.q_table[(0, 0), action] = float(action == Action.RIGHT)
        self.assertTrue(run_episode(GridWorld(1, 2, max_steps=1), policy).terminated)
        self.assertEqual(a.q_table, b.q_table)
        self.assertEqual(a.epsilon, b.epsilon)
        self.assertEqual([a.select_action((0, 0)) for _ in seq], [b.select_action((0, 0)) for _ in seq])
        self.assertEqual(random.getstate(), state)

    def test_invalid_hyperparameters(self) -> None:
        for options in [
            {"learning_rate": 0}, {"discount_factor": 1.1}, {"epsilon": -1},
            {"epsilon_decay": float("nan")}, {"min_epsilon": 0.9, "epsilon": 0.5},
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                QLearningAgent(**options)
        with self.assertRaises(TypeError):
            QLearningAgent(epsilon=True)
