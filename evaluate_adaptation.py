"""Compare frozen, scratch and warm-start Q-learning at fixed action budgets."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from checkpoint import Checkpoint, load_checkpoint
from episode_runner import run_episode
from evaluate_environment_changes import evaluate, scenarios, shortest_path_length
from gridworld import GridWorld
from q_learning_agent import GreedyPolicy, QLearningAgent

BUDGETS = (0, 100, 500, 1000, 2500, 5000, 10000)
LAYOUTS = ("control", "block-right", "block-down", "large-far", "top-right")
METRICS = ("success_rate", "mean_reward", "mean_steps", "mean_successful_steps")
SOURCES = ("checkpoints/milestone5-seed0.json", "checkpoints/milestone6-seed42.json")


def new_agent(source: QLearningAgent, seed: int, warm: bool) -> QLearningAgent:
    agent = QLearningAgent(
        seed, learning_rate=source.learning_rate, discount_factor=source.discount_factor,
        epsilon=source.initial_epsilon, min_epsilon=source.min_epsilon,
        epsilon_decay=source.epsilon_decay,
    )
    if warm:
        agent.q_table = source.q_table.copy()
    return agent


def interaction_epsilon(completed: int, decay_steps: int = 6000) -> float:
    """Exploration probability for the next attempted action."""
    return 0.05 ** (min(completed, decay_steps) / decay_steps)


def advance(world: GridWorld, agent: QLearningAgent, actions: int,
            *, interaction_offset: int | None = None) -> int:
    """Leave unfinished episodes intact between calls."""
    episodes = 0
    if interaction_offset is not None:
        agent.epsilon = interaction_epsilon(interaction_offset)
    for i in range(actions):
        position = world.position
        action = agent.select_action(position)
        result = world.step(action)
        agent.update(position, action, result)
        if interaction_offset is not None:
            agent.epsilon = interaction_epsilon(interaction_offset + i + 1)
        if result.terminated or result.truncated:
            episodes += 1
            if interaction_offset is None:
                agent.decay_epsilon()
            world.reset()
    return episodes


def measure(world: GridWorld, agent: QLearningAgent, seed: int) -> dict:
    test_world = GridWorld(**world.configuration())
    results = evaluate(test_world, GreedyPolicy(agent, seed), episodes=100)
    successes = [r.steps for r in results if r.terminated]
    return dict(success_rate=len(successes) / len(results),
                mean_reward=mean(r.total_reward for r in results),
                mean_steps=mean(r.steps for r in results),
                mean_successful_steps=mean(successes) if successes else None)


def trace(world, agent, source, seed, labels):
    """Replay the first evaluation episode with an independent tie-breaking stream."""
    steps = []

    def record(position, action, result):
        steps.append(dict(**labels, step=len(steps) + 1, position=position,
                          action=action.name, next_position=result.position,
                          source_best="|".join(a.name for a in source.best_actions(position)),
                          terminated=result.terminated, truncated=result.truncated))

    run_episode(GridWorld(**world.configuration()), GreedyPolicy(agent, seed), on_step=record)
    return steps


def experiment(saved: Checkpoint, schedule="episode", traces=None) -> list[dict]:
    layouts = scenarios(saved.world)
    rows = []
    for name in LAYOUTS:
        layout = layouts[name]
        distance = shortest_path_length(layout)
        if distance is None or distance > layout.configuration()["max_steps"]:
            raise ValueError(f"Unreachable goal in {name}")
        for seed in range(5):
            eval_seed = 10000 + seed
            for group in ("frozen", "scratch", "continued"):
                world = GridWorld(**layout.configuration())
                agent = new_agent(saved.agent, seed, warm=group != "scratch")
                interactions = 0
                completed = 0
                for budget in BUDGETS:
                    if group != "frozen":
                        offset = interactions if schedule == "interaction" else None
                        completed += advance(world, agent, budget - interactions,
                                             interaction_offset=offset)
                        interactions = budget
                    if budget == 0 or group != "frozen":
                        metrics = measure(world, agent, eval_seed)
                    labels = dict(source_seed=saved.agent.seed, scenario=name, group=group,
                                  budget=budget, interactions=interactions, shortest=distance,
                                  adaptation_seed=seed, evaluation_seed=eval_seed)
                    rows.append(dict(**labels, **metrics, completed_episodes=completed,
                                     epsilon=0.0 if group == "frozen" else agent.epsilon))
                    if traces is not None and name in ("large-far", "top-right") and group != "frozen":
                        traces.extend(trace(world, agent, saved.agent, eval_seed, labels))
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    keys = ("source_seed", "scenario", "group", "budget", "interactions", "shortest")
    batches = defaultdict(list)
    for row in rows:
        batches[tuple(row[k] for k in keys)].append(row)
    summary = []
    for key, batch in batches.items():
        record = dict(zip(keys, key))
        for metric in (*METRICS, "epsilon", "completed_episodes"):
            values = [row[metric] for row in batch if row[metric] is not None]
            record[metric + "_mean"] = mean(values) if values else None
            record[metric + "_sd"] = stdev(values) if len(values) > 1 else None
            if metric == "mean_successful_steps":
                record["seeds_with_success"] = len(values)
        summary.append(record)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=("episode", "interaction"), default="episode")
    args = parser.parse_args()
    prefix = f"adaptation_{args.schedule}"
    traces = []
    rows = []
    for path in SOURCES:
        rows.extend(experiment(load_checkpoint(path), args.schedule, traces))
    directory = Path("results")
    directory.mkdir(exist_ok=True)
    outputs = [(prefix, rows), (prefix + "_summary", summarize(rows))]
    if traces:
        outputs.append((prefix + "_trajectories", traces))
    for name, records in outputs:
        path = directory / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"{path} ({len(records)} rows)")


if __name__ == "__main__":
    main()
