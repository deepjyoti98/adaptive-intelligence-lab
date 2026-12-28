"""Matched scratch and weights-only transfer on independent fixed layouts."""

import argparse
import csv
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch

from dqn_agent import DQNAgent
from episode_runner import run_episode
from evaluate_action_masking import SOURCE, MaskedPolicy, digest, ending_period
from evaluate_adaptation import BUDGETS
from evaluate_environment_changes import shortest_path_length
from gridworld import GridWorld
from neural_q_network import NeuralQNetwork
from random_agent import RandomAgent
from train_conditioned_dqn import Greedy
from train_dqn import train_steps

TARGETS = {
    "control": {},
    "horizontal": dict(goal=(0, 4), obstacles=[(0, 2)]),
    "vertical": dict(goal=(4, 0), obstacles=[(2, 0)]),
    "multiple": dict(obstacles=[(0, 1), (1, 1), (2, 1)]),
}
ENCODERS = ("goal", "blocked")
METRICS = ("success", "reward", "steps", "optimal", "blocked_rate", "stationary", "cycle")


def initialize(world, encoder, seed, source=None, device="cpu"):
    agent = DQNAgent(seed, device, encoder=encoder)
    agent.bind(world)
    if source is not None:
        agent.online.load_state_dict(source.state_dict())
        agent.target.load_state_dict(agent.online.state_dict())
    return agent


def evaluate_policy(model, target, seed, masked):
    world = GridWorld(**TARGETS[target])
    if masked:
        policy = MaskedPolicy(world, seed, model)
    elif model is None:
        policy = RandomAgent(seed)
    else:
        policy = Greedy(model, world, seed)
    outcomes, periods = [], []
    blocked = 0
    first_failure = None

    def observe(position, action, result):
        nonlocal blocked
        blocked += position == result.position
        path.append(result.position)
        actions.append(action.name[0])

    for episode in range(30):
        path, actions = [(0, 0)], []
        result = run_episode(world, policy, on_step=observe)
        outcomes.append(result)
        period = ending_period(path) if result.truncated else 0
        periods.append(period)
        if result.truncated and first_failure is None:
            first_failure = dict(episode=episode + 1, period=period, actions="".join(actions),
                                 positions=path)
    shortest = shortest_path_length(world)
    attempts = sum(r.steps for r in outcomes)
    return dict(shortest=shortest, success=mean(r.terminated for r in outcomes),
                reward=mean(r.total_reward for r in outcomes), steps=attempts / len(outcomes),
                optimal=mean(r.terminated and r.steps == shortest for r in outcomes),
                blocked_rate=blocked / attempts, stationary=periods.count(1) / len(outcomes),
                cycle=mean(p > 1 for p in periods)), first_failure


def write_csv(path, rows):
    if rows:
        with path.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(directory, weights, smoke, device):
    paths = {(e, s): SOURCE / f"{e}-{s}.pt" for e in ENCODERS for s in range(3)}
    before = {p: digest(p) for p in paths.values()}
    sources = {key: NeuralQNetwork.load(path) for key, path in paths.items()}
    seeds = range(1 if smoke else 3)
    budgets = (0, 100, 600) if smoke else BUDGETS
    rows, failures = [], []
    training_time = evaluation_time = 0
    for target, config in TARGETS.items():
        reference = GridWorld(**config)
        distance = shortest_path_length(reference)
        if distance is None or distance > reference.configuration()["max_steps"]:
            raise ValueError(f"Unreachable target {target}")
        if smoke and target != "horizontal":
            continue
        for encoder in ENCODERS:
            tick = perf_counter()
            for seed in seeds:
                groups = [("random", None), ("scratch", None)]
                for source_seed in seeds:
                    groups.extend([("frozen", source_seed), ("warm", source_seed)])
                for group, source_seed in groups:
                    source = sources.get((encoder, source_seed))
                    world = GridWorld(**config)
                    learning = group in ("scratch", "warm")
                    agent = initialize(world, encoder, seed, source, device) if learning else None
                    for budget in budgets if learning else (0,):
                        if learning:
                            start = perf_counter()
                            train_steps(world, agent, budget - agent.interactions)
                            training_time += perf_counter() - start
                        start = perf_counter()
                        model = deepcopy(agent.online).cpu().eval() if learning else source
                        for masked in (False, True):
                            labels = dict(encoder=encoder, target=target, group=group,
                                          source=source_seed, seed=seed, eval_seed=10000 + seed,
                                          condition="masked" if masked else "greedy", budget=budget)
                            scores, failure = evaluate_policy(model, target, 10000 + seed, masked)
                            rows.append(dict(**labels, interactions=agent.interactions if learning else 0,
                                             epsilon=agent.epsilon if learning else 0 if source else None,
                                             loss=agent.last_loss if learning else None, **scores))
                            if failure:
                                failures.append(dict(**labels, **failure))
                        evaluation_time += perf_counter() - start
                    if learning:
                        tag = "scratch" if source_seed is None else f"warm{source_seed}"
                        agent.online.cpu().save(weights / f"{encoder}-{target}-{tag}-{seed}.pt")
            print(target, encoder, round(perf_counter() - tick, 2), flush=True)
    hashes = [dict(file=p.name, before=h, after=digest(p)) for p, h in before.items()]
    if any(r["before"] != r["after"] for r in hashes):
        raise RuntimeError("Source checkpoint changed")
    write_csv(directory / "hashes.csv", hashes)
    write_csv(directory / "measurements.csv", rows)
    write_csv(directory / "failures.csv", failures)
    print("Training", training_time, "evaluation", evaluation_time)
    return rows


def grouped(rows, keys):
    batches = defaultdict(list)
    for row in rows:
        batches[tuple(row[k] for k in keys)].append(row)
    return batches


def aggregate(rows, keys, fields):
    summaries = []
    for key, batch in grouped(rows, keys).items():
        result = dict(zip(keys, key))
        for field in fields:
            values = [row[field] for row in batch if row[field] is not None]
            result[field] = mean(values) if values else None
            result[field + "_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(result)
    return summaries


def analyze(rows):
    """Reduce crossed runs along each seed axis before measuring variation."""
    keys = ("encoder", "target", "condition")
    curves = (*keys, "budget")
    fields = (*METRICS, "epsilon", "loss")
    # Each scratch baseline has exactly one score for an adaptation seed and budget.
    matched = (*curves, "seed")
    scratch = grouped([r for r in rows if r["group"] == "scratch"], matched)
    if any(len(batch) != 1 for batch in scratch.values()):
        raise ValueError("Duplicate scratch measurement")
    pairs = []
    for row in rows:
        if row["group"] != "warm":
            continue
        baseline, = scratch[tuple(row[k] for k in matched)]
        pair = {k: row[k] for k in (*matched, "source")}
        for field in METRICS:
            pair[field] = row[field] - baseline[field]
        pairs.append(pair)
    by_seed = aggregate(rows, (*curves, "group", "seed"), fields)
    sources = [r for r in rows if r["source"] is not None]
    by_source = aggregate(sources, (*curves, "group", "source"), fields)
    differences = aggregate(pairs, matched, METRICS)
    source_differences = aggregate(pairs, (*curves, "source"), METRICS)
    runs = (*keys, "group", "source", "seed")
    first = []
    for key, batch in grouped(rows, runs).items():
        budgets = [r["budget"] for r in batch if r["success"] == 1]
        first.append(dict(zip(runs, key), first_perfect=min(budgets, default=None)))
    return {
        "summary": aggregate(by_seed, (*curves, "group"), fields),
        "by_source": by_source,
        "source_variation": aggregate(by_source, (*curves, "group"), fields),
        "by_seed": by_seed,
        "paired": pairs,
        "transfer": aggregate(differences, curves, METRICS),
        "transfer_by_source": source_differences,
        "first_perfect": first,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = perf_counter()
    root = Path("results/neural_transfer")
    weights = Path("checkpoints/neural_transfer")
    number = 1
    while (root / str(number)).exists() or (weights / str(number)).exists():
        number += 1
    directory = root / str(number)
    directory.mkdir(parents=True)
    print(directory, args.device, flush=True)
    rows = run(directory, weights / str(number), args.smoke, args.device)
    for name, data in analyze(rows).items():
        write_csv(directory / f"{name}.csv", data)
    print("Elapsed seconds", perf_counter() - start)


if __name__ == "__main__":
    main()
