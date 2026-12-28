"""Static changes, reachability and frozen evaluation."""

import unittest

from evaluate_environment_changes import evaluate, scenarios, shortest_path_length
from gridworld import Action, GridWorld
from q_learning_agent import GreedyPolicy, QLearningAgent
from random_agent import RandomAgent


class EnvironmentChangeTests(unittest.TestCase):
    def test_layouts_and_settings(self) -> None:
        original = GridWorld(max_steps=50, movement_reward=-2, goal_reward=20)
        worlds = scenarios(original)
        self.assertEqual(len(set(worlds.values()) | {original}), 7)
        for name, world in worlds.items():
            config = world.configuration()
            for key in ("start", "movement_reward", "goal_reward", "max_steps"):
                self.assertEqual(config[key], original.configuration()[key])
            expected = {"large-far": 12, "top-right": 4}.get(name, 8)
            self.assertEqual(shortest_path_length(world), expected)
        self.assertEqual(worlds["control"].configuration(), original.configuration())
        self.assertEqual(worlds["large"].configuration()["columns"], 7)
        self.assertEqual(worlds["block-right"].configuration()["obstacles"], [(0, 1)])
        self.assertEqual(worlds["block-down"].configuration()["obstacles"], [(1, 0)])

    def test_path_edge_cases(self) -> None:
        self.assertEqual(shortest_path_length(GridWorld(1, 1)), 0)
        self.assertIsNone(shortest_path_length(GridWorld(1, 3, obstacles=[(0, 1)])))
        detour = GridWorld(2, 3, goal=(0, 2), obstacles=[(0, 1)])
        self.assertEqual(shortest_path_length(detour), 4)

    def test_replay_and_frozen_values(self) -> None:
        agent = QLearningAgent(0)
        agent.q_table[(0, 0), Action.RIGHT] = 2.5
        before = agent.q_table.copy()
        for world in scenarios(GridWorld()).values():
            self.assertEqual(evaluate(world, GreedyPolicy(agent, 5), 10),
                             evaluate(world, GreedyPolicy(agent, 5), 10))
            self.assertEqual(evaluate(world, RandomAgent(4), 10),
                             evaluate(world, RandomAgent(4), 10))
        self.assertEqual(agent.q_table, before)
