"""Finite-horizon ranking, replanning and frozen-model isolation."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from episode_runner import run_episode
from evaluate_action_masking import digest
from evaluate_planning import environments, exact_table, original_maps
from evaluate_world_model import predictions
from gridworld import Action, GridWorld
from model_based_planner import Planner
from world_model import ACTIONS, GOALS, WorldModel


class PlanningTests(unittest.TestCase):
    def test_discount_and_predicted_stop(self):
        goal = (0, 4)
        table = predictions("boundary", ())
        planner = Planner(table, goal, 5, 0)
        plan = planner.best((0, 2), 5)[0]
        self.assertAlmostEqual(plan.value, -1 + 0.95 * 10)
        self.assertEqual(plan.positions, ((0, 3), goal))
        table[goal, (0, 0), Action.UP] = ((1, 2), True)
        plan = Planner(table, goal, 3, 0).best((0, 0), 3)[0]
        self.assertEqual((plan.value, plan.positions), (10, ((1, 2),)))

    def test_exhaustive_ranking(self):
        table = exact_table(((0, 1), (2, 3)))
        for goal, horizon in product(GOALS, (1, 2, 3, 4)):
            scores = {}
            for sequence in product(ACTIONS, repeat=horizon):
                position = (0, 0)
                total = 0
                for i, action in enumerate(sequence):
                    position, end = table[goal, position, action]
                    total += (10 if end else -1) * 0.95 ** i
                    if end:
                        break
                scores[sequence] = total, -sum(abs(x-y) for x, y in zip(position, goal))
            top = max(scores.values())
            expected = {seq[0] for seq, score in scores.items() if score == top}
            planner = Planner(table, goal, horizon, 5)
            choices = planner.best((0, 0), horizon)
            self.assertEqual({p.actions[0] for p in choices}, expected)
            self.assertAlmostEqual(choices[0].value, top[0])
            queries = planner.queries
            planner.best((0, 0), horizon)
            self.assertEqual(queries, planner.queries)

    def test_ties(self):
        table = predictions("boundary", ())
        planners = [Planner(table, (4, 4), 3, 9) for _ in range(2)]
        first, second = [[p.select_action((0, 0)) for _ in range(40)] for p in planners]
        self.assertEqual(first, second)
        self.assertEqual(set(first), {Action.RIGHT, Action.DOWN})

    def test_replans_after_unexpected_collision(self):
        world = GridWorld(goal=(0, 4), obstacles=[(0, 1)], max_steps=2)
        table = predictions("boundary", ())
        table[(0, 4), (0, 1), Action.DOWN] = ((0, 4), True)
        planner = Planner(table, (0, 4), 3, 0)
        self.assertEqual(planner.best((0, 0), 3)[0].actions, (Action.RIGHT, Action.DOWN))
        with patch.object(planner, "select_action", wraps=planner.select_action) as select:
            run_episode(world, planner)
        self.assertEqual([c.args[0] for c in select.call_args_list], [(0, 0), (0, 0)])
        self.assertEqual(world.position, (0, 0))

    def test_isolated_predictions_and_checkpoint(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            WorldModel("map").save(path, 0, 1)
            before = digest(path)
            with (patch.object(GridWorld, "step", side_effect=AssertionError),
                  patch("evaluate_planning.shortest_path_length", side_effect=AssertionError),
                  patch("evaluate_planning.exact_table", side_effect=AssertionError)):
                table = predictions(WorldModel.load(path), [(0, 1)])
                Planner(table, (4, 4), 10, 3).select_action((0, 0))
            self.assertEqual(digest(path), before)

    def test_fresh_maps(self):
        old = {b for _, _, b in original_maps()}
        layouts = environments()
        self.assertEqual(layouts, environments())
        fresh = {b for split, _, b in layouts if split == "fresh"}
        self.assertEqual(len(fresh), 16)
        self.assertTrue(old.isdisjoint(fresh))
        self.assertNotIn(((0, 1), (1, 1), (2, 1)), fresh)
