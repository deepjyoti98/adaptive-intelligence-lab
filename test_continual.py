"""Continual-learning regression tests using small synthetic sessions."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from continual_session import ContinualSession, NEURAL, penalty, sample_batch
from dynamic_gridworld import DynamicGridWorld, connected, pairs, prior_maps
from dynamic_session import DynamicSession, inputs, predict
from evaluate_continual import fresh_pairs
from evaluate_dynamic import manifest, save_snapshot
from evaluate_online_adaptation import navigation, retention
from gridworld import Action
from online_world_model import Config
from summarize_continual import changes, contrasts
from verify_dynamic import verify_manifest
from world_model import GOALS, WorldModel, encode


class ContinualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.model = WorldModel("map")
        self.maps = {"A": ((1, 0), (2, 2)), "B": ((0, 1), (2, 2))}
        self.goal = GOALS[0]
        self.schedule = (0, 5, 10, 15)

    def agent(self, name="uniform", strength=.1):
        schedule = (0,) if name == "static" else self.schedule
        world = DynamicGridWorld(self.goal, self.maps, schedule)
        return ContinualSession(world, self.goal, name, 2, self.model, Config(), strength)

    def assert_same(self, left, right):
        self.assertEqual(left.history, right.history)
        self.assertEqual(left.rng.getstate(), right.rng.getstate())
        self.assertEqual(left.planner.rng.getstate(), right.planner.rng.getstate())
        for a, b in zip(left.model.parameters(), right.model.parameters()):
            self.assertTrue(torch.equal(a, b))
        torch.testing.assert_close(left.optimizer.state_dict(), right.optimizer.state_dict())

    def test_uniform_matches_previous_algorithm(self):
        world = DynamicGridWorld(self.goal, self.maps, self.schedule)
        old = DynamicSession(world, self.goal, "neural", 2, self.model)
        new = self.agent()
        for budget in (5, 10, 15, 42):
            old.advance(budget)
            new.advance(budget)
            self.assert_same(old, new)

    def test_one_context_and_static_prefix(self):
        baseline = self.agent()
        baseline.advance(5)
        for name in ("static", "balanced"):
            agent = self.agent(name)
            agent.advance(5)
            self.assert_same(agent, baseline)
            self.assertEqual(agent.curve, baseline.curve)
        agent = self.agent("static")
        agent.advance(21)
        self.assertFalse(agent.world.events)
        self.assertEqual({r[0] for r in agent.replay}, {"A"})

    def test_mandatory_latest_and_disjoint_samples(self):
        replay = [("A", i) for i in range(40)] + [("B", i) for i in range(40)]
        latest = ("B", 99)
        batch, stats = sample_batch(latest, replay, 32, True, Random(2))
        self.assertIs(batch[0], latest)
        self.assertEqual(stats, (16, 16, 0, 0, 0, 0))
        self.assertEqual(len(set(batch)), 32)
        self.assertTrue(set(batch[1:]).issubset(replay))
        self.assertEqual(sample_batch(latest, replay, 32, True, Random(2))[0], batch)
        self.assertEqual(sample_batch(latest, replay, 7, True, Random(2))[1][:2], (3, 4))

    def test_shortages_fill_from_other_context(self):
        for latest, earlier, expected in (("B", "A", (31, 1, 0, 15, 15, 0)),
                                          ("A", "B", (1, 31, 15, 0, 0, 15))):
            replay = [(earlier, i) for i in range(35)]
            batch, stats = sample_batch((latest, 35), replay, 32, True, Random(0))
            self.assertEqual(stats, expected)
            self.assertEqual(len(set(batch)), 32)
        self.assertEqual(sample_batch(("A", 0), [], 32, True, Random(0))[1], (1, 0, 0, 0, 0, 0))

    def test_historical_features_after_switch(self):
        agent = self.agent("combined")
        with patch.object(agent.planner, "select_action", return_value=Action.UP):
            agent.advance(6)
        self.assertEqual(agent.curve[-1][4:], (5, 1, 0, 2, 2, 0))
        for i, (name, x, y, z) in enumerate(agent.replay):
            self.assertEqual(name, "A" if i < 5 else "B")
            self.assertEqual(x.tolist(), encode((0, 0), self.goal, Action.UP, self.maps[name], "map"))
            self.assertEqual((y, z), (0, 0.))

    def test_immutable_reference(self):
        agent = self.agent("anchor")
        agent.advance(20)
        for original, ref in zip(self.model.parameters(), agent.reference):
            self.assertFalse(ref.requires_grad)
            self.assertNotEqual(original.data_ptr(), ref.data_ptr())
            self.assertTrue(torch.equal(original, ref))
            self.assertIsNone(ref.grad)
        self.assertGreater(agent.displacement(), 0)

    def test_penalty_value_gradient_and_total(self):
        agent = self.agent("anchor")
        with torch.no_grad():
            agent.model.termination.bias.add_(2)
        cost = penalty(agent.model, agent.reference)
        self.assertAlmostEqual(cost.item(), 4, places=5)
        (agent.strength * cost).backward()
        self.assertAlmostEqual(agent.model.termination.bias.grad.item(), .4, places=6)
        agent.advance(1)
        pred, raw, weighted, total = agent.curve[0][:4]
        self.assertAlmostEqual(raw, 4, places=5)
        self.assertAlmostEqual(weighted, .4, places=6)
        self.assertAlmostEqual(total, pred + weighted, places=5)

    def test_zero_strength_equivalence(self):
        for simple, regularized in (("uniform", "anchor"), ("balanced", "combined")):
            a, b = self.agent(simple), self.agent(regularized, 0)
            a.advance(25)
            b.advance(25)
            self.assert_same(a, b)

    def test_probe_isolation_and_budgets(self):
        for name in NEURAL:
            agent, twin = self.agent(name), self.agent(name)
            for t in (0, 5, 8, 10, 20):
                agent.advance(t)
                self.assertEqual((agent.world.completed, agent.updates, len(agent.replay)), (t, t, t))
                for blocks in self.maps.values():
                    navigation(agent.snapshot(blocks), self.goal, blocks, 8, [0])
                retention(agent.model, (agent.x, torch.zeros(100), torch.zeros(100)))
            twin.advance(20)
            self.assert_same(agent, twin)

    def test_acquired_and_pretrained_losses(self):
        r = changes({1, 2}, {1, 2, 3, 4}, {1, 4, 5}, {1, 3, 4}, {2, 4}, {1, 3, 4}, 5, 5)
        self.assertEqual((r["acquired"], r["damaged"], r["lost_acquired"]), (2, 2, 1))
        self.assertEqual((r["restored"], r["restored_acquired"]), (1, 1))
        self.assertEqual((r["b_positive"], r["b_negative"]), (2, 1))
        self.assertEqual((r["a_backward"], r["b_forward"]), (-.2, .2))

    def test_factorial_pairing(self):
        rows = [dict(pair=1, goal=self.goal, source=0, seed=seed, method=m, score=x + 100 * seed)
                for seed in (0, 1) for m, x in zip(NEURAL, (1, 3, 4, 8, 0))]
        effects = list(contrasts(rows, ["score"]))
        self.assertEqual([r["score"] for r in effects], [2, 3, 7, -1, 3, 4, 2] * 2)

    def test_fresh_connected_pairs(self):
        previous = prior_maps() | {b for p in pairs() for b in p.values()}
        fresh = list(fresh_pairs())
        maps = {b for p in fresh for b in p.values()}
        self.assertEqual(len(maps), 12)
        self.assertTrue(previous.isdisjoint(maps))
        self.assertTrue(all(connected(b) and 2 <= len(b) <= 6 for b in maps))
        self.assertTrue(all(len(set(p["A"]) ^ set(p["B"])) in (1, 2) for p in fresh))

    def test_intermediate_reload_and_manifests(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "weights"
            folder.mkdir()
            agent = self.agent("combined")
            labels = dict(seed=2, pair="combined-1", source=0)
            snapshots = {}
            for t in (0, 5, 10):
                agent.advance(t)
                file = save_snapshot(agent, folder, labels, t, {0: "test"})
                snapshots[file] = {b: agent.snapshot(b) for b in self.maps.values()}
            manifest(root, folder)
            verify_manifest(root / "manifest.csv")
            for file, tables in snapshots.items():
                model = WorldModel.load(folder / file)
                for b, table in tables.items():
                    self.assertEqual(predict(model, self.goal, b, inputs(self.goal, b, "cpu"), {}), table)
            (folder / file).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_manifest(root / "manifest.csv")
