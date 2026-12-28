"""Compare three DQN observations on seven training and two held-out layouts."""

import argparse
import csv
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

import torch

from dqn_agent import DQNAgent
from evaluate_environment_changes import evaluate, shortest_path_length
from gridworld import GridWorld, Position
from neural_q_network import ACTIONS, DIMENSIONS, NeuralQNetwork, observation
from random_agent import RandomAgent

BUDGETS = (0, 1000, 5000, 10000, 20000, 30000)
LAYOUTS = {(goal, obstacle): dict(goal=goal, obstacles=[] if obstacle is None else [obstacle])
           for goal in ((4, 4), (0, 4), (4, 0)) for obstacle in (None, (0, 1), (1, 0))}
HELD_OUT = {((0, 4), (0, 1)), ((4, 0), (1, 0))}
TRAIN = tuple(key for key in LAYOUTS if key not in HELD_OUT)
METRICS = ("success", "reward", "steps", "optimal")


class Training:
    def __init__(self, encoder: str, seed: int, device: str = "cpu"):
        self.agent = DQNAgent(seed, device, encoder=encoder, decay_steps=18000)
        self.rng = Random(f"layouts-{seed}")
        self.counts = Counter()
        self.start_episode()

    def start_episode(self):
        self.layout = self.rng.choice(TRAIN)
        self.world = GridWorld(**LAYOUTS[self.layout])
        self.agent.bind(self.world)

    def advance_to(self, budget: int):
        while self.agent.interactions < budget:
            if self.world.terminated or self.world.truncated:
                self.start_episode()
            position = self.world.position
            action = self.agent.select_action(position)
            self.agent.update(position, action, self.world.step(action))
            self.counts[self.layout] += 1


class Greedy:
    """Cache action ties for this fixed network and layout during evaluation."""

    def __init__(self, model: NeuralQNetwork, world: GridWorld, seed: int):
        self.model = model
        self.world = world
        self.rng = Random(seed)
        self.choices = {}

    @torch.inference_mode()
    def select_action(self, position: Position):
        if position not in self.choices:
            state = observation(self.world, position, self.model.encoder)
            values = self.model(torch.tensor(state)).tolist()
            best = max(values)
            self.choices[position] = [a for a, v in zip(ACTIONS, values) if v == best]
        return self.rng.choice(self.choices[position])


def measure(model: NeuralQNetwork | None, seed: int, budget: int, counts: Counter) -> list[dict]:
    rows = []
    if model is not None:
        model = deepcopy(model).cpu().eval()
    for key, config in LAYOUTS.items():
        world = GridWorld(**config)
        policy = Greedy(model, world, 10000 + seed) if model else RandomAgent(10000 + seed)
        results = evaluate(world, policy, episodes=30)
        shortest = shortest_path_length(world)
        goal, obstacle = key
        rows.append(dict(encoder=model.encoder if model else "random", seed=seed, budget=budget,
                         split="held-out" if key in HELD_OUT else "train", goal=goal,
                         obstacle=obstacle or "none", interactions=counts[key], shortest=shortest,
                         success=mean(r.terminated for r in results),
                         reward=mean(r.total_reward for r in results),
                         steps=mean(r.steps for r in results),
                         optimal=mean(r.terminated and r.steps == shortest for r in results)))
    return rows


def aggregate(rows, keys, across_seeds):
    batches = defaultdict(list)
    for row in rows:
        batches[tuple(row[k] for k in keys)].append(row)
    output = []
    for key, batch in batches.items():
        record = dict(zip(keys, key))
        for metric in METRICS:
            values = [row[metric] for row in batch]
            record[metric] = mean(values)
            if across_seeds:
                record[metric + "_sd"] = stdev(values) if len(values) > 1 else None
        output.append(record)
    return output


def export(directory, rows):
    keys = ("encoder", "budget", "split")
    seeds = aggregate(rows, (*keys, "seed"), False)
    layouts = aggregate(rows, (*keys, "goal", "obstacle", "shortest"), True)
    for name, data in [("measurements", rows), ("environments", layouts),
                       ("seeds", seeds), ("summary", aggregate(seeds, keys, True))]:
        with (directory / f"{name}.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--interactions", type=int, default=30000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--encoders", nargs="+", choices=DIMENSIONS, default=list(DIMENSIONS))
    args = parser.parse_args()
    if args.interactions < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.encoders)) != len(args.encoders):
        parser.error("Use positive interactions and distinct seeds and encoders")
    torch.set_num_threads(1)
    start = perf_counter()
    root = Path("results/conditioned_dqn")
    weights = Path("checkpoints/conditioned_dqn")
    run = 1
    while (root / str(run)).exists() or (weights / str(run)).exists():
        run += 1
    directory = root / str(run)
    directory.mkdir(parents=True)
    print(directory, args.device, flush=True)
    budgets = [b for b in BUDGETS if b < args.interactions] + [args.interactions]
    rows = []
    for seed in args.seeds:
        baseline = measure(None, seed, 0, Counter())
        for budget in budgets:
            rows.extend(dict(row, budget=budget) for row in baseline)
        for encoder in args.encoders:
            session = Training(encoder, seed, args.device)
            train_time = eval_time = 0
            for budget in budgets:
                tick = perf_counter()
                session.advance_to(budget)
                train_time += perf_counter() - tick
                tick = perf_counter()
                rows.extend(measure(session.agent.online, seed, budget, session.counts))
                eval_time += perf_counter() - tick
            path = weights / str(run) / f"{encoder}-{seed}.pt"
            session.agent.online.cpu().save(path)
            print(path, path.stat().st_size, "train", round(train_time, 3),
                  "eval", round(eval_time, 3), flush=True)
    export(directory, rows)
    print("Elapsed seconds", perf_counter() - start)


if __name__ == "__main__":
    main()
