"""Sequential matched-budget DQN and baseline experiments on default GridWorld."""

import argparse
import csv
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch

from dqn_agent import DQNAgent, DQNConfig
from episode_runner import Agent
from evaluate_adaptation import BUDGETS, advance
from evaluate_environment_changes import evaluate, shortest_path_length
from gridworld import GridWorld
from neural_q_network import NeuralAgent, NeuralQNetwork
from q_learning_agent import GreedyPolicy, QLearningAgent
from random_agent import RandomAgent


def train_steps(world: GridWorld, agent: DQNAgent, count: int) -> None:
    for _ in range(count):
        position = world.position
        action = agent.select_action(position)
        result = world.step(action)
        agent.update(position, action, result)
        if result.terminated or result.truncated:
            world.reset()


def metrics(policy: Agent) -> dict:
    world = GridWorld()
    shortest = shortest_path_length(world)
    outcomes = evaluate(world, policy, episodes=100)
    lengths = [r.steps for r in outcomes if r.terminated]
    return dict(success=len(lengths) / len(outcomes), reward=mean(r.total_reward for r in outcomes),
                steps=mean(r.steps for r in outcomes), successful_steps=mean(lengths) if lengths else None,
                shortest=shortest, optimal=lengths.count(shortest) / len(outcomes))


def evaluate_dqn(agent: DQNAgent, seed: int) -> dict:
    return metrics(NeuralAgent(deepcopy(agent.online).cpu(), seed))


def experiment(seed: int, device: str, limit: int, path: Path, config: DQNConfig = DQNConfig()) -> list[dict]:
    agent = DQNAgent(seed, device, config)
    table = QLearningAgent(seed)
    world, table_world = GridWorld(), GridWorld()
    evaluation_seed = 10000 + seed
    rows = []
    previous = 0
    for budget in [b for b in BUDGETS if b < limit] + [limit]:
        count = budget - previous
        start = perf_counter()
        train_steps(world, agent, count)
        dqn_seconds = perf_counter() - start
        start = perf_counter()
        advance(table_world, table, count, interaction_offset=previous)
        table_seconds = perf_counter() - start
        previous = budget
        for group in ("dqn", "tabular", "random"):
            start = perf_counter()
            if group == "dqn":
                scores = evaluate_dqn(agent, evaluation_seed)
                seconds, epsilon = dqn_seconds, agent.epsilon
            elif group == "tabular":
                scores = metrics(GreedyPolicy(table, evaluation_seed))
                seconds, epsilon = table_seconds, table.epsilon
            else:
                scores = metrics(RandomAgent(evaluation_seed))
                seconds, epsilon = 0, None
            rows.append(dict(seed=seed, evaluation_seed=evaluation_seed, group=group, budget=budget,
                             interactions=0 if group == "random" else budget, epsilon=epsilon,
                             updates=agent.updates if group == "dqn" else None,
                             loss=agent.last_loss if group == "dqn" else None,
                             train_seconds=seconds, eval_seconds=perf_counter() - start, **scores))
    agent.online.cpu().save(path)
    print(seed, agent.updates, "updates", path, path.stat().st_size, "bytes", flush=True)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"], row["budget"]].append(row)
    output = []
    for (group, budget), batch in groups.items():
        record = dict(group=group, budget=budget, seeds=len(batch))
        for key in ("success", "reward", "steps", "successful_steps", "optimal", "epsilon",
                    "loss", "train_seconds", "eval_seconds"):
            values = [r[key] for r in batch if r[key] is not None]
            record[key + "_mean"] = mean(values) if values else None
            record[key + "_sd"] = stdev(values) if len(values) > 1 else None
            if key == "successful_steps":
                record["seeds_with_success"] = len(values)
        output.append(record)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--interactions", type=int, default=10000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--load", type=Path)
    parser.add_argument("--eval-seed", type=int, default=10000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.load:
        print(metrics(NeuralAgent(NeuralQNetwork.load(args.load), args.eval_seed)))
        return
    if args.interactions < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide positive interactions and distinct seeds")
    start = perf_counter()
    directory = Path("results/dqn")
    directory.mkdir(parents=True, exist_ok=True)
    run = 1
    while (directory / str(run)).exists() or (Path("checkpoints/dqn") / str(run)).exists():
        run += 1
    directory = directory / str(run)
    directory.mkdir()
    rows = []
    print("Device", args.device, "results", directory, flush=True)
    for seed in args.seeds:
        path = Path("checkpoints/dqn") / str(run) / f"seed{seed}.pt"
        rows.extend(experiment(seed, args.device, args.interactions, path))
    for name, records in [("measurements", rows), ("summary", summarize(rows))]:
        with (directory / f"{name}.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print("Elapsed seconds", perf_counter() - start)


if __name__ == "__main__":
    main()
