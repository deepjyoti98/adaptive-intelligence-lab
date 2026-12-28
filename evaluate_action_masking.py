"""Frozen-policy diagnostics for the nine Milestone 8.3 checkpoints."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

import torch

from episode_runner import run_episode
from evaluate_environment_changes import shortest_path_length
from gridworld import GridWorld, Position
from neural_q_network import ACTIONS, DIMENSIONS, NeuralQNetwork, observation
from random_agent import RandomAgent
from train_conditioned_dqn import Greedy, HELD_OUT, LAYOUTS, METRICS

SOURCE = Path("checkpoints/conditioned_dqn/2")
REFERENCE = Path("results/conditioned_dqn/2/measurements.csv")
FIELDS = (*METRICS, "blocked_rate", "unique_positions", "revisits", "never_left",
          "stationary_end", "cycle_end")


def available(world: GridWorld, position: Position):
    flags = observation(world, position, "blocked")[4:]
    return [action for action, blocked in zip(ACTIONS, flags) if not blocked]


class MaskedPolicy:
    """Uniform valid moves or uniform ties among the highest valid scores."""

    def __init__(self, world: GridWorld, seed: int, model: NeuralQNetwork | None = None):
        self.world = world
        self.model = model
        self.rng = Random(seed)
        self.choices = {}

    @torch.inference_mode()
    def select_action(self, position: Position):
        if position not in self.choices:
            valid = available(self.world, position)
            if not valid:
                # Every attempt is a self-transition. Use the first action as a no-op.
                valid = [ACTIONS[0]]
            if self.model is not None:
                features = observation(self.world, position, self.model.encoder)
                scores = dict(zip(ACTIONS, self.model(torch.tensor(features)).tolist()))
                best = max(scores[a] for a in valid)
                valid = [a for a in valid if scores[a] == best]
            self.choices[position] = valid
        return self.rng.choice(self.choices[position])


def ending_period(path: list[Position]) -> int:
    """Smallest position block repeated three times at the end, or zero."""
    for size in range(1, len(path) // 3 + 1):
        if path[-3 * size:] == path[-size:] * 3:
            return size
    return 0


@torch.inference_mode()
def measure(model, seed, key, masked, traces):
    world = GridWorld(**LAYOUTS[key])
    evaluation_seed = 10000 + seed
    if masked:
        policy = MaskedPolicy(world, evaluation_seed, model)
    elif model is None:
        policy = RandomAgent(evaluation_seed)
    else:
        policy = Greedy(model, world, evaluation_seed)
    encoder = model.encoder if model else "random"
    labels = dict(encoder=encoder, seed=seed, evaluation_seed=evaluation_seed,
                  condition="masked" if masked else "unrestricted",
                  split="diagnostic" if key in HELD_OUT else "train",
                  goal=key[0], obstacle=key[1] or "none")
    record = encoder == "blocked" and key in HELD_OUT
    outcomes, unique, periods = [], [], []
    blocked = 0

    def observe(position, action, result):
        nonlocal blocked
        path.append(result.position)
        blocked += position == result.position
        if record and not outcomes:
            features = observation(world, position, encoder)
            scores = model(torch.tensor(features)).tolist()
            valid = available(world, position)
            traces.append(dict(**labels, step=world.step_count, position=position,
                               observation=features, **{f"q_{a.name}": q for a, q in zip(ACTIONS, scores)},
                               available="|".join(a.name for a in valid),
                               blocked="|".join(a.name for a in ACTIONS if a not in valid),
                               action=action.name, next_position=result.position, reward=result.reward,
                               terminated=result.terminated, truncated=result.truncated))

    for _ in range(30):
        path = [world.configuration()["start"]]
        outcome = run_episode(world, policy, on_step=observe)
        outcomes.append(outcome)
        unique.append(len(set(path)))
        periods.append(ending_period(path) if outcome.truncated else 0)
    shortest = shortest_path_length(world)
    attempts = sum(r.steps for r in outcomes)
    return dict(**labels, shortest=shortest, success=mean(r.terminated for r in outcomes),
                reward=mean(r.total_reward for r in outcomes), steps=attempts / len(outcomes),
                optimal=mean(r.terminated and r.steps == shortest for r in outcomes),
                blocked_rate=blocked / attempts if attempts else 0, unique_positions=mean(unique),
                revisits=(attempts + len(outcomes) - sum(unique)) / len(outcomes),
                never_left=unique.count(1), stationary_end=periods.count(1),
                cycle_end=sum(p > 1 for p in periods))


def verify(rows):
    def identity(row):
        return row["encoder"], int(row["seed"]), str(row["goal"]), str(row["obstacle"])

    with REFERENCE.open(newline="") as file:
        reference = {identity(r): r for r in csv.DictReader(file) if r["budget"] == "30000"}
    if set(reference) != {identity(r) for r in rows}:
        raise ValueError("Missing or unexpected reference layouts")
    for row in rows:
        original = reference[identity(row)]
        for field in (*METRICS, "shortest"):
            if row[field] != float(original[field]):
                raise ValueError(f"Reference mismatch for {identity(row)} {field}")


def aggregate(rows, keys, deviations=True):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for key, group in groups.items():
        record = dict(zip(keys, key))
        for field in FIELDS:
            values = [r[field] for r in group]
            record[field] = mean(values)
            if deviations:
                record[field + "_sd"] = stdev(values)
        output.append(record)
    return output


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    start = perf_counter()
    paths = {(encoder, seed): SOURCE / f"{encoder}-{seed}.pt"
             for encoder in DIMENSIONS for seed in range(3)}
    before = {path: digest(path) for path in paths.values()}
    models = {key: NeuralQNetwork.load(path) for key, path in paths.items()}
    models.update({("random", seed): None for seed in range(3)})
    rows, traces = [], []
    for masked in (False, True):
        for (_, seed), model in models.items():
            for key in LAYOUTS:
                rows.append(measure(model, seed, key, masked, traces))
        if not masked:
            verify(rows)
            print("Verified", len(rows), "original measurements")
    hashes = [dict(file=path.name, before=value, after=digest(path)) for path, value in before.items()]
    if any(r["before"] != r["after"] for r in hashes):
        raise RuntimeError("Checkpoint hash changed")
    keys = ("encoder", "condition", "split")
    seeds = aggregate(rows, (*keys, "seed"), False)
    layouts = aggregate(rows, (*keys, "goal", "obstacle", "shortest"))
    root = Path("results/action_masking")
    run = 1
    while (root / str(run)).exists():
        run += 1
    directory = root / str(run)
    directory.mkdir(parents=True)
    for name, data in [("measurements", rows), ("environments", layouts), ("seeds", seeds),
                       ("summary", aggregate(seeds, keys)), ("trajectories", traces), ("hashes", hashes)]:
        with (directory / f"{name}.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(directory, "seconds", perf_counter() - start)


if __name__ == "__main__":
    main()
