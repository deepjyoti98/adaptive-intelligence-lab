"""Tests for layout-disjoint world-model learning and autonomous predictions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from evaluate_environment_changes import shortest_path_length
from evaluate_world_model import imagine, rollouts
from gridworld import Action, GridWorld
from train_world_model import fit, layouts, tensors, transitions
from world_model import ACTIONS, GOALS, WorldModel, encode, predicted_reward


class WorldModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_encoding(self):
        for i, action in enumerate(ACTIONS):
            basic = encode((1, 2), (4, 4), action, [(2, 3)], "basic")
            mapped = encode((1, 2), (4, 4), action, [(2, 3)], "map")
            self.assertEqual(len(basic), 54)
            self.assertEqual(len(mapped), 79)
            self.assertEqual(mapped[:54], basic)
            self.assertEqual([j for j, bit in enumerate(mapped) if bit], [7, 49, 50 + i, 67])

    def test_layouts_and_reproducibility(self):
        maps = layouts()
        self.assertEqual(maps, layouts())
        self.assertEqual(len({blocks for _, _, blocks in maps}), 48)
        self.assertEqual([sum(s == split for s, _, _ in maps)
                          for split in ("train", "validation", "test")], [32, 8, 8])
        for _, _, blocks in maps:
            self.assertTrue(2 <= len(blocks) <= 6)
            self.assertFalse(set(blocks).intersection((*GOALS, (0, 0))))
            self.assertNotEqual(blocks, ((0, 1), (1, 1), (2, 1)))
            for goal in GOALS:
                self.assertIsNotNone(shortest_path_length(GridWorld(goal=goal, obstacles=blocks)))
        self.assertEqual(list(transitions(maps[0])), list(transitions(layouts()[0])))

    def test_simulator_labels(self):
        rows = list(transitions(("train", 0, ((0, 1), (2, 2)))))
        self.assertEqual(len(rows), 3 * 22 * 4)
        for r in rows:
            world = GridWorld(start=r["position"], goal=r["goal"], obstacles=r["obstacles"])
            result = world.step(Action[r["action"]])
            self.assertEqual((r["next_position"], r["terminated"], r["reward"]),
                             (result.position, result.terminated, predicted_reward(result.terminated)))
        self.assertTrue(any(r["position"] == (0, 0) and r["action"] == "RIGHT"
                            and r["next_position"] == (0, 0) and r["reward"] == -1 for r in rows))
        self.assertTrue(any(r["terminated"] and r["reward"] == 10 for r in rows))

    def test_updates_and_round_trip(self):
        torch.manual_seed(0)
        model = WorldModel("map", 16)
        data = tensors(list(transitions(layouts()[0])), "map", "cpu")
        inputs = data[0][:7]
        before, end = model(inputs)
        self.assertEqual(before.shape, (7, 25))
        self.assertEqual(end.shape, (7,))
        history, epoch = fit(model, data, data, 0, 3, 64, 0.001)
        self.assertEqual(history[epoch - 1]["validation_loss"], min(r["validation_loss"] for r in history))
        self.assertFalse(torch.equal(before, model(inputs)[0]))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            model.save(path, 0, epoch)
            restored = WorldModel.load(path)
            for expected, actual in zip(model(inputs), restored(inputs)):
                self.assertTrue(torch.equal(expected, actual))

    def test_feedback_and_independent_termination(self):
        start, wrong, goal = (0, 0), (2, 2), (0, 4)
        actions = [Action.RIGHT] * 10
        table = {(goal, start, Action.RIGHT): (wrong, False),
                 (goal, wrong, Action.RIGHT): (goal, True)}
        path = imagine(table, goal, start, actions)
        self.assertEqual(path, [(wrong, False)] + [(goal, True)] * 9)
        truth = [((0, i), False) for i in (1, 2, 3)] + [(goal, True)] * 7
        trials = [(goal, start, actions, truth)]
        counts = rollouts(trials, table, [wrong], [], {})
        self.assertEqual(counts[1]["invalid"], 1)
        self.assertEqual(counts[10]["correct"], 1)
        self.assertEqual(counts[10]["exact"], 0)
        self.assertEqual(counts[10]["early"], 1)
        self.assertEqual(counts[10]["first_1"], 1)
        table[goal, wrong, Action.RIGHT] = (wrong, False)
        self.assertEqual(rollouts(trials, table, [wrong], [], {})[10]["missed"], 1)
