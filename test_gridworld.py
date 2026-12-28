"""Behavioral tests for the GridWorld environment."""

import unittest

from gridworld import Action, GridWorld, StepResult


class GridWorldTests(unittest.TestCase):
    def test_default_layout(self) -> None:
        self.assertEqual(GridWorld().render(), "A....\n.....\n.....\n.....\n....G")

    def test_four_actions_and_replay(self) -> None:
        world = GridWorld(2, 3, start=(0, 1), goal=(1, 2))
        moves = (Action.LEFT, Action.DOWN, Action.UP, Action.RIGHT)
        for _ in range(2):
            self.assertEqual(world.reset(), (0, 1))
            self.assertEqual([world.step(a).position for a in moves],
                             [(0, 0), (1, 0), (0, 0), (0, 1)])

    def test_edges_and_obstacles(self) -> None:
        blocks = [(0, 1)]
        world = GridWorld(2, 3, obstacles=blocks)
        blocks.clear()
        for action in (Action.UP, Action.LEFT, Action.RIGHT):
            self.assertEqual(world.step(action), StepResult((0, 0), -1.0, False, False))
        self.assertEqual(world.step_count, 3)
        self.assertEqual(world.render(), "A#.\n..G")
        world.step(Action.DOWN)
        self.assertEqual(world.step(Action.DOWN).position, (1, 0))
        east = GridWorld(2, 3, start=(0, 2))
        self.assertEqual(east.step(Action.RIGHT).position, (0, 2))

    def test_goal_and_reset(self) -> None:
        world = GridWorld(1, 2)
        self.assertFalse(world.terminated)
        self.assertEqual(world.step(Action.RIGHT), StepResult((0, 1), 10.0, True, False))
        self.assertTrue(world.terminated)
        with self.assertRaises(RuntimeError):
            world.step(Action.LEFT)
        self.assertEqual(world.step_count, 1)
        self.assertEqual(world.render(), ".A")
        self.assertEqual(world.reset(), (0, 0))
        self.assertFalse(world.terminated)
        self.assertEqual(world.step_count, 0)
        self.assertTrue(world.step(Action.RIGHT).terminated)

    def test_start_at_goal(self) -> None:
        world = GridWorld(1, 1)
        for _ in range(2):
            self.assertTrue(world.terminated)
            self.assertFalse(world.truncated)
            with self.assertRaises(RuntimeError):
                world.step(Action.DOWN)
            self.assertEqual(world.step_count, 0)
            world.reset()

    def test_goal_on_final_step(self) -> None:
        world = GridWorld(1, 3, max_steps=2, movement_reward=-0.25, goal_reward=3)
        self.assertEqual(world.step(Action.RIGHT), StepResult((0, 1), -0.25, False, False))
        self.assertEqual(world.step(Action.RIGHT), StepResult((0, 2), 3.0, True, False))
        self.assertEqual(world.step_count, 2)

    def test_default_limit_and_reset(self) -> None:
        world = GridWorld()
        for _ in range(99):
            self.assertFalse(world.step(Action.UP).truncated)
        self.assertEqual(world.step(Action.RIGHT), StepResult((0, 1), -1.0, False, True))
        with self.assertRaises(RuntimeError):
            world.step(Action.RIGHT)
        self.assertEqual(world.step_count, 100)
        self.assertEqual(world.position, (0, 1))
        self.assertEqual(world.reset(), (0, 0))
        self.assertEqual(world.step_count, 0)
        self.assertFalse(world.truncated)
        self.assertFalse(world.step(Action.RIGHT).truncated)

    def test_blocked_final_step(self) -> None:
        world = GridWorld(obstacles=[(0, 1)], max_steps=1, movement_reward=0.5)
        self.assertEqual(world.step(Action.RIGHT), StepResult((0, 0), 0.5, False, True))

    def test_invalid_configuration(self) -> None:
        for options, error in [
            ({"rows": 0}, ValueError), ({"columns": -2}, ValueError),
            ({"rows": True}, TypeError), ({"columns": 2.5}, TypeError),
            ({"start": (0,)}, TypeError), ({"goal": (1, False)}, TypeError),
            ({"start": (-1, 0)}, ValueError), ({"goal": (0, 5)}, ValueError),
            ({"obstacles": [(5, 0)]}, ValueError),
            ({"obstacles": [(0, 0)]}, ValueError),
            ({"obstacles": [(4, 4)]}, ValueError),
            ({"max_steps": True}, TypeError), ({"max_steps": 1.5}, TypeError),
            ({"max_steps": 0}, ValueError), ({"max_steps": -1}, ValueError),
            ({"movement_reward": True}, TypeError), ({"goal_reward": "10"}, TypeError),
            ({"movement_reward": float("nan")}, ValueError),
            ({"goal_reward": float("inf")}, ValueError),
            ({"goal_reward": 10**400}, ValueError),
        ]:
            with self.subTest(options=options), self.assertRaises(error):
                GridWorld(**options)

    def test_invalid_action(self) -> None:
        world = GridWorld()
        with self.assertRaises(TypeError):
            world.step("RIGHT")
        self.assertEqual(world.position, (0, 0))
        self.assertEqual(world.step_count, 0)
