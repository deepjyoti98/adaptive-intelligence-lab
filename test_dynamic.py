"""Dynamic changes must preserve episodes and isolate contexts and probes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from dynamic_gridworld import DynamicGridWorld, connected, pairs, prior_maps
from dynamic_session import DynamicSession
from evaluate_dynamic import manifest, save_snapshot
from evaluate_online_adaptation import navigation
from gridworld import Action
from verify_dynamic import load_memory, verify_manifest
from world_model import GOALS, WorldModel, encode, index


class DynamicTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.source = WorldModel("map")
        self.maps = {"A": ((1, 0), (2, 2)), "B": ((0, 1), (2, 2))}
        self.goal = GOALS[0]

    def session(self, method, schedule=(0, 1, 2)):
        world = DynamicGridWorld(self.goal, self.maps, schedule)
        return DynamicSession(world, self.goal, method, 0, self.source)

    def test_safe_switch(self):
        w = DynamicGridWorld(self.goal, self.maps, (0, 1))
        w.step(Action.DOWN)
        self.assertTrue(w.prepare())
        self.assertEqual((w.position, w.step_count, w.reward), ((0, 0), 1, -1))
        self.assertEqual(w.step(Action.DOWN).position, (1, 0))
        for cell in ((0, 0), *GOALS):
            with self.assertRaises(ValueError):
                DynamicGridWorld(self.goal, dict(self.maps, B=(cell,)))

    def test_deferred_switch(self):
        w = DynamicGridWorld(self.goal, self.maps, (0, 1, 4))
        w.step(Action.RIGHT)
        self.assertFalse(w.prepare())
        self.assertEqual(w.position, (0, 1))
        w.step(Action.LEFT)
        self.assertTrue(w.prepare())
        self.assertEqual(w.events, [dict(phase=1, requested=1, target="B", actual=2,
                                         delay=1, status="switched")])
        self.assertEqual((w.step_count, w.reward), (2, -2))

    def test_unrealized_request_expires(self):
        w = self.session("exact").world
        w.step(Action.RIGHT)
        w.step(Action.UP)
        w.step(Action.LEFT)
        self.assertEqual([e["status"] for e in w.events], ["unrealized", "already_active"])
        self.assertEqual(w.realized, 0)
        self.assertIsNone(w.events[0]["actual"])

    def test_memory_restored_only_for_its_context(self):
        agent = self.session("memory")
        key = self.goal, (0, 0), Action.DOWN
        before_b = agent.snapshot(self.maps["B"])
        with patch.object(agent.planner, "select_action", side_effect=[Action.DOWN, Action.UP]):
            agent.advance(1)
            agent.prepare()
            self.assertEqual(agent.planner.table, before_b)
            agent.advance(2)
            agent.prepare()
        self.assertEqual(agent.planner.table[key], ((0, 0), False))
        self.assertEqual(agent.memory[self.maps["A"], *key], ((0, 0), -1., False))
        self.assertEqual(len(agent.memory), 2)
        self.assertFalse(agent.replay)

    def test_replay_context_and_continuous_updates(self):
        agent = self.session("neural")
        optimizer = agent.optimizer
        with patch.object(agent.planner, "select_action", return_value=Action.DOWN):
            agent.advance(2)
        self.assertIs(agent.optimizer, optimizer)
        self.assertEqual(agent.updates, 2)
        self.assertEqual(len(agent.replay), 2)
        self.assertFalse(agent.memory)
        for (x, y, z), name, pos in zip(agent.replay, "AB", [(0, 0), (1, 0)]):
            self.assertEqual(x.tolist(), encode((0, 0), self.goal, Action.DOWN, self.maps[name], "map"))
            self.assertEqual((y, z), (index(pos), 0.))
        for state in optimizer.state.values():
            self.assertEqual(state["step"].item(), 2)

    def test_caches_refresh_on_change_and_learning(self):
        for method in ("frozen", "memory", "neural", "exact"):
            agent = self.session(method)
            agent.planner.best((0, 0), 5)
            with patch.object(agent.planner, "select_action", return_value=Action.UP):
                agent.advance(1)
            if method in ("memory", "neural"):
                self.assertFalse(agent.planner.cache)
            self.assertEqual(agent.planner.table, agent.snapshot(self.maps["A"]))
            agent.planner.best((0, 0), 5)
            agent.prepare()
            self.assertFalse(agent.planner.cache)
            self.assertEqual(agent.planner.table, agent.snapshot(self.maps["B"]))

    def test_both_map_evaluations_are_isolated(self):
        agent, twin = self.session("neural"), self.session("neural")
        agent.advance(1)
        for blocks in self.maps.values():
            navigation(agent.snapshot(blocks), self.goal, blocks, 8, range(5))
        agent.advance(7)
        twin.advance(7)
        self.assertEqual(agent.history, twin.history)
        self.assertEqual(agent.rng.getstate(), twin.rng.getstate())
        self.assertEqual(agent.planner.rng.getstate(), twin.planner.rng.getstate())
        torch.testing.assert_close(agent.model.state_dict(), twin.model.state_dict())
        torch.testing.assert_close(agent.optimizer.state_dict(), twin.optimizer.state_dict())

    def test_budgets_and_schedule(self):
        agent = self.session("frozen", (0, 100, 200, 300))
        with patch.object(agent.planner, "select_action", return_value=Action.UP):
            for budget in (0, 100, 125, 200, 225, 300, 325, 400):
                agent.advance(budget)
                self.assertEqual(agent.world.completed, budget)
                self.assertEqual(agent.world.step_count, budget % 100)
        self.assertEqual([r["active"] for r in agent.history], list("A"*100+"B"*100)*2)
        self.assertEqual([e["actual"] for e in agent.world.events], [100, 200, 300])

    def test_fresh_connected_pairs(self):
        generated = list(pairs())
        self.assertEqual(generated, list(pairs()))
        maps = {b for pair in generated for b in pair.values()}
        self.assertEqual(len(maps), 12)
        self.assertTrue(maps.isdisjoint(prior_maps()))
        for blocks in maps:
            self.assertTrue(2 <= len(blocks) <= 6 and connected(blocks))
        for pair in generated:
            self.assertIn(len(set(pair["A"]) ^ set(pair["B"])), (1, 2))

    def test_checkpoint_reload_and_manifest(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            weights = folder / "weights"
            weights.mkdir()
            for method in ("memory", "neural"):
                agent = self.session(method)
                agent.advance(3)
                labels = dict(pair=1, goal=self.goal, method=method, source=0, seed=0)
                path = weights / save_snapshot(agent, weights, labels, 3, {0: "test"})
                if method == "memory":
                    self.assertEqual(load_memory(path), agent.memory)
                else:
                    torch.testing.assert_close(WorldModel.load(path).state_dict(), agent.model.state_dict())
            manifest(folder, weights)
            verify_manifest(folder / "manifest.csv")
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_manifest(folder / "manifest.csv")
