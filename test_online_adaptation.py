"""Online updates must use real experience and isolated evaluations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from evaluate_action_masking import digest
from evaluate_online_adaptation import compare, layouts, navigation
from evaluate_planning import environments, exact_table, original_maps
from gridworld import Action, GridWorld, StepResult
from online_world_model import Config, METHODS, Session
from train_world_model import loss
from world_model import CELLS, WorldModel, index


class OnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(1)
        self.model = WorldModel("map").eval()
        self.goal = (4, 4)
        self.blocks = ((0, 1), (1, 0))

    def session(self, method, **kwargs):
        return Session(self.model, method, self.goal, self.blocks, 1, Config(**kwargs))

    def test_independent_weights_and_checkpoint(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "map.pt"
            self.model.save(path, 0, 1)
            before = digest(path)
            source = WorldModel.load(path)
            agent = Session(source, "neural", self.goal, self.blocks, 1)
            self.assertFalse(agent.optimizer.state)
            self.assertFalse(agent.replay)
            for a, b in zip(source.parameters(), agent.model.parameters()):
                self.assertTrue(torch.equal(a, b))
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
            agent.advance(2)
            self.assertTrue(any(not torch.equal(a, b) for a, b in
                                zip(source.parameters(), agent.model.parameters())))
            self.assertEqual(before, digest(path))
            self.assertFalse(agent.planner.cache)
            self.assertEqual(agent.updates, 2)

    def test_override_and_scope(self):
        session = self.session("memory")
        key = self.goal, (0, 0), Action.DOWN
        for action in Action:
            session.table[self.goal, (0, 0), action] = ((0, 0), False)
        session.table[key] = ((1, 0), True)
        session.advance(1)
        self.assertEqual(session.memory[key], ((0, 0), -1., False))
        self.assertEqual(session.table[key], ((0, 0), False))
        self.assertFalse(session.planner.cache)
        self.assertEqual(session.updates, 0)
        other = Session(self.model, "memory", (0, 4), (), 1)
        self.assertFalse(other.memory)
        self.assertNotIn(key, other.table)
        self.assertFalse(session.optimizer)

    def test_latest_labels_and_capacity(self):
        session = self.session("neural", capacity=2, batch=2)
        key = self.goal, (3, 4), Action.DOWN
        session.learn(key, StepResult(self.goal, 10., True, False))
        self.assertEqual(session.replay[-1], (session.indices[key], index(self.goal), 1.))
        session.learn(key, StepResult((3, 4), -1., False, True))
        self.assertEqual(session.replay[-1][-1], 0.)
        session.advance(3)
        self.assertEqual(len(session.replay), 2)
        self.assertEqual(session.replay[-1][1:], (0, 0.))

    def test_minibatch_contains_latest_and_prior_real_examples(self):
        session = self.session("neural", batch=3)
        session.advance(5)
        previous = list(session.replay)
        with patch("online_world_model.loss", wraps=loss) as objective:
            session.advance(6)
        _, inputs, positions, ends = objective.call_args.args
        self.assertEqual(len(inputs), 3)
        for i, features in enumerate(inputs):
            options = previous if i else [session.replay[-1]]
            self.assertTrue(any(torch.equal(features, session.inputs[key])
                                and positions[i].item() == pos and ends[i].item() == end
                                for key, pos, end in options))

    def test_budgets_and_episode_continuity(self):
        for method in METHODS:
            session = self.session(method)
            for budget in (0, 25, 100, 101):
                session.advance(budget)
                self.assertEqual(len(session.history), budget)
                self.assertEqual(session.world.step_count, budget % 100)
                self.assertEqual(session.updates, budget if method == "neural" else 0)
            self.assertTrue(session.history[99]["truncated"])
            self.assertFalse(session.history[99]["terminated"])
            if method == "frozen":
                self.assertEqual(session.original, session.table)

    def test_measurement_isolation(self):
        agent, twin = self.session("neural"), self.session("neural")
        agent.advance(8)
        state = torch.get_rng_state()
        navigation(agent.table.copy(), self.goal, self.blocks, 8, range(5))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        agent.advance(15)
        twin.advance(15)
        self.assertEqual(agent.history, twin.history)
        self.assertEqual(agent.replay, twin.replay)
        self.assertEqual(agent.planner.rng.getstate(), twin.planner.rng.getstate())
        for x, y in zip(agent.model.parameters(), twin.model.parameters()):
            self.assertTrue(torch.equal(x, y))
            torch.testing.assert_close(agent.optimizer.state[x], twin.optimizer.state[y])

    def test_neural_refresh_and_replanning(self):
        # A small logit margin lets one real collision flip both prediction heads.
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
            self.model.position.bias[index((1, 1))] = 0.0001
        agent = self.session("neural")
        agent.advance(1)
        self.assertEqual(agent.updates, 1)
        self.assertTrue(agent.planner.last_plan.terminated)
        self.assertEqual(agent.planner.last_plan.positions, ((1, 1),))

        with torch.inference_mode():
            logits, ends = agent.model(agent.inputs)
        fresh = {key: (CELLS[row.argmax().item()], end.item() >= 0)
                 for key, row, end in zip(agent.keys, logits, ends)}
        self.assertNotEqual(fresh, agent.original)
        self.assertEqual(agent.table, fresh)

        # Replan from the same state so a stale cached plan would be reused.
        agent.planner.select_action(agent.world.position)
        plan = agent.planner.last_plan
        self.assertFalse(plan.terminated)
        self.assertEqual(plan.positions, ((0, 0),) * agent.planner.horizon)

    def test_prediction_categories_across_real_budgets(self):
        # Bias-only predictions switch from start to goal after the first success.
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
            self.model.termination.bias.fill_(-0.0001)
        goal = (0, 1)
        agent = Session(self.model, "neural", goal, (), 1)
        # The adjacent test goal is outside the experiment's three standard goals.
        truth = {}
        for position in CELLS:
            if position != goal:
                for action in Action:
                    result = GridWorld(start=position, goal=goal).step(action)
                    truth[goal, position, action] = result.position, result.terminated
        right = goal, (0, 0), Action.RIGHT
        up = goal, (0, 0), Action.UP

        def measure(budget, expected):
            agent.advance(budget)
            self.assertEqual(agent.seen, expected)
            rows = compare(agent.table.copy(), agent.original, agent.seen, truth, ())
            self.assertEqual([r["n"] for r in rows], [96, len(expected), 96 - len(expected)])
            return rows

        total, observed, unseen = measure(0, set())
        for metric in ("accuracy", "blocked_accuracy", "precision", "recall", "invalid_rate"):
            self.assertIsNone(observed[metric])
        self.assertIsNone(total["precision"])
        self.assertEqual(unseen["recall"], 0)

        # Script only actions. GridWorld, resets, replay and updates remain real.
        actions = [Action.RIGHT, Action.RIGHT, Action.UP]
        with patch.object(agent.planner, "select_action", side_effect=actions):
            for budget in (1, 2):
                total, observed, unseen = measure(budget, {right})
                self.assertEqual((observed["corrected"], observed["damaged"]), (1, 0))
                self.assertEqual((unseen["corrected"], unseen["damaged"]), (2, 3))
                self.assertEqual((total["tp"], total["predicted"], total["goals"]), (3, 96, 3))
                self.assertEqual((unseen["precision"], unseen["recall"]), (2 / 95, 1))
            total, observed, unseen = measure(3, {right, up})
            self.assertEqual((observed["corrected"], observed["damaged"]), (1, 1))
            self.assertEqual((observed["precision"], observed["recall"]), (0.5, 1))
            self.assertEqual((unseen["corrected"], unseen["damaged"]), (2, 2))
            self.assertEqual((unseen["precision"], unseen["recall"]), (2 / 94, 1))

    def test_prediction_subsets(self):
        truth = exact_table(())
        key = self.goal, (0, 0), Action.UP
        original = truth.copy()
        original[key] = ((0, 1), False)
        total, observed, unseen = compare(truth, original, {key}, truth, ())
        self.assertEqual(observed["corrected"], 1)
        self.assertEqual(observed["original_accuracy"], 0)
        self.assertEqual(total["n"], unseen["n"] + 1)
        self.assertEqual(unseen["corrected"], 0)
        self.assertIsNone(compare(truth, original, set(), truth, ())[1]["accuracy"])

    def test_layout_isolation(self):
        previous = {b for _, _, b in original_maps() + environments()}
        rows = list(layouts())
        fresh = {b for split, _, b, _ in rows if split == "fresh"}
        self.assertEqual(len(fresh), 12)
        self.assertEqual(len(rows), 37)
        self.assertTrue(fresh.isdisjoint(previous))
        self.assertEqual(rows, list(layouts()))
