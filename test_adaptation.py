"""Interaction accounting, reproducibility and source isolation."""

import tempfile
from contextlib import chdir
import unittest
from pathlib import Path
from unittest.mock import patch

from checkpoint import load_checkpoint, save_checkpoint
from evaluate_adaptation import BUDGETS, advance, interaction_epsilon, measure, new_agent, trace
from gridworld import Action, GridWorld
from q_learning_agent import QLearningAgent


class AdaptationTests(unittest.TestCase):
    def test_cli_schedule_outputs(self) -> None:
        from evaluate_adaptation import main

        def sample(checkpoint, schedule, traces):
            traces.append({"step": 1})
            return [{"schedule": schedule}]

        for args, schedule in [([], "episode"), (["--schedule", "episode"], "episode"),
                               (["--schedule", "interaction"], "interaction")]:
            with self.subTest(args=args), tempfile.TemporaryDirectory() as folder, chdir(folder):
                with (patch("sys.argv", ["evaluate_adaptation.py", *args]),
                      patch("evaluate_adaptation.load_checkpoint"),
                      patch("evaluate_adaptation.experiment", side_effect=sample),
                      patch("evaluate_adaptation.summarize", side_effect=list)):
                    main()
                prefix = f"adaptation_{schedule}"
                self.assertEqual({p.name for p in Path("results").iterdir()},
                                 {prefix + suffix for suffix in (".csv", "_summary.csv", "_trajectories.csv")})
                self.assertIn(schedule, Path("results", prefix + ".csv").read_text().splitlines()[1:])

    def test_exponential_schedule(self) -> None:
        self.assertEqual(interaction_epsilon(0), 1.0)
        self.assertAlmostEqual(interaction_epsilon(3000), 0.05 ** 0.5)
        self.assertGreater(interaction_epsilon(5999), 0.05)
        self.assertEqual(interaction_epsilon(6000), 0.05)
        self.assertEqual(interaction_epsilon(10000), 0.05)

    def test_matched_exploration_across_episode_boundaries(self) -> None:
        source = QLearningAgent(42)
        source.q_table[(0, 0), Action.RIGHT] = 9
        scratch, warm = (new_agent(source, 2, warm) for warm in (False, True))
        blocked = GridWorld(1, 3, obstacles=[(0, 1)], max_steps=73)
        other = GridWorld()
        previous = completed = 0
        with patch.object(scratch, "update", wraps=scratch.update) as updates:
            for target in BUDGETS:
                count = target - previous
                completed += advance(blocked, scratch, count, interaction_offset=previous)
                advance(other, warm, count, interaction_offset=previous)
                self.assertEqual(updates.call_count, target)
                self.assertEqual((completed, blocked.step_count), divmod(target, 73))
                self.assertEqual(scratch.epsilon, warm.epsilon)
                self.assertEqual(warm.epsilon, interaction_epsilon(target))
                previous = target

    def test_interaction_evaluation_and_trace_isolation(self) -> None:
        agent, twin = QLearningAgent(3), QLearningAgent(3)
        world, reference = GridWorld(), GridWorld()
        advance(world, agent, 37, interaction_offset=0)
        measure(world, agent, 10003)
        trace(world, agent, twin, 10003, {})
        advance(world, agent, 963, interaction_offset=37)
        advance(reference, twin, 1000, interaction_offset=0)
        self.assertEqual((world.position, world.step_count), (reference.position, reference.step_count))
        self.assertEqual(agent.q_table, twin.q_table)
        self.assertEqual(agent.epsilon, twin.epsilon)

    def test_exact_budgets_with_blocked_actions(self) -> None:
        world = GridWorld(1, 3, obstacles=[(0, 1)], max_steps=73)
        agent = QLearningAgent(3)
        previous = 0
        with patch.object(agent, "update", wraps=agent.update) as update:
            for target in BUDGETS:
                advance(world, agent, target - previous)
                self.assertEqual(update.call_count, target)
                self.assertEqual(world.step_count, target % 73)
                self.assertEqual(world.position, (0, 0))
                previous = target

    def test_evaluation_does_not_change_training(self) -> None:
        world, reference = GridWorld(), GridWorld()
        agent, twin = QLearningAgent(4), QLearningAgent(4)
        advance(world, agent, 17)
        state = (world.position, world.step_count, agent.epsilon, agent.q_table.copy())
        self.assertEqual(measure(world, agent, 10004), measure(world, agent, 10004))
        self.assertEqual(state, (world.position, world.step_count, agent.epsilon, agent.q_table))
        advance(world, agent, 483)
        advance(reference, twin, 500)
        self.assertEqual(agent.q_table, twin.q_table)
        self.assertEqual(agent.epsilon, twin.epsilon)
        self.assertEqual(world.position, reference.position)

    def test_checkpoint_and_independent_copies(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.json"
            source = QLearningAgent(42)
            source.q_table[(0, 0), Action.RIGHT] = 2.0
            source.decay_epsilon()
            save_checkpoint(path, GridWorld(), source, 1)
            before = path.read_bytes()
            saved = load_checkpoint(path)
            warm = new_agent(saved.agent, 1, True)
            frozen = new_agent(saved.agent, 1, True)
            scratch = new_agent(saved.agent, 1, False)
            self.assertEqual(scratch.q_table, {})
            self.assertEqual(warm.epsilon, scratch.epsilon)
            self.assertEqual(warm.epsilon, source.initial_epsilon)
            self.assertEqual(warm.q_table, source.q_table)
            self.assertIsNot(frozen.q_table, saved.agent.q_table)
            advance(GridWorld(), warm, 100)
            self.assertNotEqual(warm.q_table, frozen.q_table)
            self.assertEqual(frozen.q_table, source.q_table)
            self.assertEqual(saved.agent.q_table, source.q_table)
            self.assertEqual(before, path.read_bytes())
