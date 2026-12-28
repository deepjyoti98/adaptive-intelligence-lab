"""Frozen model-based navigation with independent post-decision diagnostics."""

import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

import torch

from episode_runner import run_episode
from evaluate_action_masking import MaskedPolicy, digest, ending_period
from evaluate_environment_changes import shortest_path_length
from evaluate_neural_transfer import TARGETS, write_csv
from evaluate_world_model import HORIZONS, predictions
from gridworld import GridWorld
from model_based_planner import Planner
from public_artifacts import historical_csv
from random_agent import RandomAgent
from world_model import ACTIONS, CELLS, GOALS, WIDTH, WorldModel

SOURCE = Path("checkpoints/world_model/2")
DATA = Path("results/world_model/2/transitions.csv")


def original_maps():
    with historical_csv(DATA) as file:
        maps = {(r["split"], int(r["layout"]), r["obstacles"]) for r in csv.DictReader(file)}
    return [(s, i, ast.literal_eval(b)) for s, i, b in sorted(maps)]


def environments():
    old = original_maps()
    result = [("diagnostic", i, b) for s, i, b in old if s == "test"]
    used = {b for _, _, b in old}
    if len(used) != 48 or len(result) != 8:
        raise ValueError("Expected the original 48 layouts with eight test layouts")
    used.update(tuple(sorted(c.get("obstacles", []))) for c in TARGETS.values())
    cells = [p for p in CELLS if p != (0, 0) and p not in GOALS]
    rng = Random(9200)
    for i in range(16):
        while True:
            blocks = tuple(sorted(rng.sample(cells, 2 + i % 5)))
            if blocks in used:
                continue
            if all(shortest_path_length(GridWorld(goal=g, obstacles=blocks)) is not None for g in GOALS):
                used.add(blocks)
                result.append(("fresh", 48 + i, blocks))
                break
    return result


def exact_table(blocks):
    """Only the simulator planner uses this table for decisions."""
    table = {}
    for goal in GOALS:
        for pos in CELLS:
            if pos == goal or pos in blocks:
                continue
            for action in ACTIONS:
                step = GridWorld(start=pos, goal=goal, obstacles=blocks).step(action)
                table[goal, pos, action] = step.position, step.terminated
    return table


def check_plan(start, goal, blocks, plan):
    """Replay the already selected sequence independently from the actual state."""
    simulator = GridWorld(start=start, goal=goal, obstacles=blocks)
    actual = []
    for action in plan.actions:
        result = simulator.step(action)
        actual.append(result.position)
        if result.terminated:
            break
    mismatch = tuple(actual) != plan.positions or simulator.terminated != plan.terminated
    return tuple(actual), mismatch, plan.terminated and not simulator.terminated


def episode(world, policy, labels, blocks, shortest, truth):
    path = [(0, 0)]
    trace = []
    decisions = []

    def observe(position, action, result):
        path.append(result.position)
        if isinstance(policy, Planner):
            decisions.append((position, policy.last_plan, result))

    start = perf_counter()
    outcome = run_episode(world, policy, on_step=observe)
    elapsed = perf_counter() - start
    period = ending_period(path) if outcome.truncated else 0
    blocked = sum(a == b for a, b in zip(path, path[1:]))
    row = dict(**labels, shortest=shortest, success=int(outcome.terminated),
               reward=outcome.total_reward, steps=outcome.steps,
               successful_steps=outcome.steps if outcome.terminated else None,
               optimal=int(outcome.terminated and outcome.steps == shortest),
               excess=outcome.steps - shortest if outcome.terminated else None,
               blocked=blocked, stationary=int(period == 1), cycle=int(period > 1),
               episode_seconds=elapsed, queries=0)
    if not decisions:
        return row, trace
    chosen = set()
    previous = None
    for number, (pos, plan, result) in enumerate(decisions, 1):
        actual, mismatch, false_goal = check_plan(pos, world.configuration()["goal"], blocks, plan)
        chosen.update(zip((pos,) + plan.positions, plan.actions))
        overlap = min(len(previous.actions) - 1, len(plan.actions)) if previous else 0
        changed = bool(overlap and previous.actions[1:1 + overlap] != plan.actions[:overlap])
        trace.append(dict(**labels, step=number, position=pos, action=plan.actions[0].name,
                          imagined_actions=" ".join(a.name for a in plan.actions),
                          imagined_positions=plan.positions, predicted_return=plan.value,
                          predicted_end=plan.terminated, actual_next=result.position,
                          reward_observed=result.reward, terminated=result.terminated,
                          truncated=result.truncated, checked_positions=actual,
                          next_error=(plan.positions[0] != result.position or
                                      (plan.terminated and len(plan.actions) == 1) != result.terminated),
                          plan_error=mismatch, false_goal=false_goal, changed=changed,
                          obstacle=any(p in blocks for p in plan.positions)))
        previous = plan
    # Compare distinct valid state-action pairs only after the real episode finishes.
    explored = {(p, a) for p, depth in policy.cache for a in ACTIONS
                if (policy.goal, p, a) in truth}
    errors = {(p, a) for p, a in explored
              if policy.table[policy.goal, p, a] != truth[policy.goal, p, a]}
    row.update(queries=policy.queries, chosen_pairs=len(explored & chosen),
               chosen_errors=len(errors & chosen), other_pairs=len(explored - chosen),
               other_errors=len(errors - chosen),
               false_success_failure=int(outcome.truncated and any(t["false_goal"] for t in trace)))
    for field in ("next_error", "plan_error", "false_goal", "changed", "obstacle"):
        row[field] = mean(t[field] for t in trace)
    return row, trace


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for key, batch in groups.items():
        record = dict(zip(keys, key))
        for field in ("success", "reward", "steps", "successful_steps", "optimal", "excess",
                      "stationary", "cycle", "queries", "planning_seconds", "plan_error",
                      "next_error", "false_goal", "false_success_failure", "obstacle", "changed"):
            values = [r[field] for r in batch if r.get(field) is not None]
            record[field] = mean(values) if values else None
            record[field + "_sd"] = stdev(values) if len(values) > 1 else None
        record["blocked_rate"] = sum(r["blocked"] for r in batch) / sum(r["steps"] for r in batch)
        for group in ("chosen", "other"):
            pairs = sum(r.get(group + "_pairs", 0) for r in batch)
            errors = sum(r.get(group + "_errors", 0) for r in batch)
            record[group + "_error_rate"] = errors / pairs if pairs else None
        output.append(record)
    return output


class TimedPlanner(Planner):
    planning_seconds = 0.

    def select_action(self, position):
        start = perf_counter()
        action = super().select_action(position)
        self.planning_seconds += perf_counter() - start
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = perf_counter()
    paths = {(name, s): SOURCE / f"{name}-{s}.pt" for name in WIDTH for s in range(3)}
    before = {path: digest(path) for path in paths.values()}
    models = {key: WorldModel.load(path) for key, path in paths.items()}
    maps = environments()
    if args.smoke:
        maps = maps[:1]
    seeds = list(range(10000, 10001 if args.smoke else 10005))
    settings = dict(layout_seed=9200, horizons=HORIZONS, discount=0.95, evaluation_seeds=seeds,
                    smoke=args.smoke, source=str(SOURCE), threads=1, device="cpu")
    rows, traces, preprocessing, definitions = [], [], [], []
    recorded = set()
    for split, number, blocks in maps:
        distances = {}
        for goal in GOALS:
            distance = shortest_path_length(GridWorld(goal=goal, obstacles=blocks))
            if distance is None:
                raise ValueError("Unreachable goal")
            distances[goal] = distance
            definitions.append(dict(split=split, layout=number, obstacles=blocks, goal=goal, bfs=distance))
        tick = perf_counter()
        truth = exact_table(blocks)
        exact_seconds = perf_counter() - tick
        for (name, seed), model in [*models.items(), (("boundary", None), "boundary"),
                                    (("exact", None), None), (("random", None), None),
                                    (("masked_random", None), None)]:
            tick = perf_counter()
            table = truth if name == "exact" else predictions(model, blocks) if model else None
            if table:
                preprocessing.append(dict(split=split, layout=number, model=name, seed=seed,
                                          predictions=len(table), seconds=exact_seconds if name == "exact"
                                          else perf_counter() - tick))
            for goal in GOALS:
                world = GridWorld(goal=goal, obstacles=blocks)
                for horizon in HORIZONS if table else (0,):
                    for evaluation_seed in seeds:
                        labels = dict(split=split, layout=number, goal=goal, model=name, seed=seed,
                                      horizon=horizon, evaluation_seed=evaluation_seed)
                        if table:
                            policy = TimedPlanner(table, goal, horizon, evaluation_seed)
                        elif name == "random":
                            policy = RandomAgent(evaluation_seed)
                        else:
                            policy = MaskedPolicy(world, evaluation_seed)
                        row, trace = episode(world, policy, labels, blocks, distances[goal], truth)
                        row["planning_seconds"] = policy.planning_seconds if table else 0.
                        rows.append(row)
                        example = (split, name, seed, horizon, row["success"], row.get("false_success_failure"))
                        if trace and example not in recorded:
                            traces.extend(trace)
                            recorded.add(example)
    hashes = [dict(file=p.name, before=h, after=digest(p)) for p, h in before.items()]
    if any(r["before"] != r["after"] for r in hashes):
        raise RuntimeError("Source checkpoint changed")
    keys = ("split", "model", "horizon")
    individuals = aggregate(rows, (*keys, "seed"))
    layouts = aggregate(rows, (*keys, "layout"))
    summary = aggregate(rows, keys)
    for record in summary:
        metrics = [field[:-3] for field in record if field.endswith("_sd")]
        for metric in metrics:
            del record[metric + "_sd"]
        for suffix, data in (("seed", individuals), ("layout", layouts)):
            batch = [r for r in data if all(r[k] == record[k] for k in keys)]
            for metric in metrics + ["blocked_rate"]:
                values = [r[metric] for r in batch if r[metric] is not None]
                record[metric + "_" + suffix + "_sd"] = stdev(values) if len(values) > 1 else None
    root = Path("results/planning")
    run = 1
    while (root / str(run)).exists():
        run += 1
    directory = root / str(run)
    directory.mkdir(parents=True)
    (directory / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for name, data in [("environments", definitions), ("measurements", rows),
                       ("models", individuals), ("layouts", layouts), ("summary", summary),
                       ("trajectories", traces), ("hashes", hashes), ("preprocessing", preprocessing)]:
        write_csv(directory / f"{name}.csv", data)
    print(directory, len(rows), "episodes", perf_counter() - start, "seconds")


if __name__ == "__main__":
    main()
