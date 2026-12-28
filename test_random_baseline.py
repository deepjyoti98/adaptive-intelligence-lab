"""Tests for random action selection, episode bookkeeping and evaluation."""

import random
import unittest
from unittest.mock import Mock, call

from episode_runner import EpisodeResult, run_episode
from evaluate_random import report
from gridworld import Action, GridWorld
from random_agent import RandomAgent


class BaselineTests(unittest.TestCase):
    def test_seeded_streams(self) -> None:
        state = random.getstate()
        first, second = RandomAgent(17), RandomAgent(17)
        actions = [first.select_action((0, 0)) for _ in range(64)]
        self.assertEqual(actions, [second.select_action((2, 3)) for _ in actions])
        self.assertEqual(set(actions), set(Action))
        self.assertEqual(state, random.getstate())

    def test_runner_resets_and_passes_current_position(self) -> None:
        world = GridWorld(1, 3)
        world.step(Action.RIGHT)
        agent = Mock()
        agent.select_action.return_value = Action.RIGHT
        self.assertEqual(run_episode(world, agent), EpisodeResult(9.0, 2, True, False))
        self.assertEqual(agent.select_action.call_args_list, [call((0, 0)), call((0, 1))])

    def test_blocked_attempts_and_truncation(self) -> None:
        world = GridWorld(max_steps=2, movement_reward=-0.25)
        agent = Mock()
        agent.select_action.return_value = Action.UP
        result = run_episode(world, agent)
        self.assertEqual(result, EpisodeResult(-0.5, 2, False, True))
        self.assertIn("Mean steps for successful episodes: N/A", report([result]))

    def test_start_at_goal(self) -> None:
        agent = Mock()
        result = run_episode(GridWorld(1, 1), agent)
        agent.select_action.assert_not_called()
        self.assertEqual(result, EpisodeResult(0.0, 0, True, False))

    def test_mixed_statistics(self) -> None:
        results = [EpisodeResult(9, 2, True, False), EpisodeResult(-4, 4, False, True)]
        self.assertEqual(report(results).splitlines(), [
            "Episodes: 2", "Success rate: 50.0%", "Truncation rate: 50.0%",
            "Mean total reward: 2.500", "Mean episode length: 3.000",
            "Mean steps for successful episodes: 2.000",
        ])
