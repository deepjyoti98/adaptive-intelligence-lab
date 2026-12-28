"""Evaluate frozen snapshots independently from online world-model adaptation."""

import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import torch

from episode_runner import run_episode
from evaluate_action_masking import digest, ending_period
from evaluate_environment_changes import shortest_path_length
from evaluate_neural_transfer import TARGETS, write_csv
from evaluate_planning import DATA, SOURCE, exact_table, original_maps
from gridworld import GridWorld
from model_based_planner import Planner
from online_world_model import METHODS, Config, Session
from public_artifacts import historical_csv
from summarize_online import summarize
from train_world_model import tensors
from world_model import CELLS, GOALS, WorldModel


def layouts():
    used = {b for _, _, b in original_maps()}
    used.update(tuple(sorted(c.get("obstacles", []))) for c in TARGETS.values())
    with historical_csv(Path("results/planning/2/environments.csv")) as stream:
        previous = {int(r["layout"]): ast.literal_eval(r["obstacles"]) for r in csv.DictReader(stream)}
    used.update(previous.values())
    yield "diagnostic", 50, previous[50], (4, 0)
    rng = Random(9300)
    cells = [p for p in CELLS if p not in GOALS and p != (0, 0)]
    for number in range(12):
        while True:
            blocks = tuple(sorted(rng.sample(cells, 2 + number % 5)))
            if blocks not in used and all(shortest_path_length(GridWorld(goal=g, obstacles=blocks))
                                          is not None for g in GOALS):
                break
        used.add(blocks)
        for goal in GOALS:
            yield "fresh", 64 + number, blocks, goal


def navigation(table, goal, blocks, shortest, seeds, *, horizon=5, discount=0.95):
    """Only a copied transition table enters the evaluation planner."""
    world = GridWorld(goal=goal, obstacles=blocks)
    outcomes, periods = [], []
    blocked = 0
    for seed in seeds:
        path = [world.reset()]
        policy = Planner(table, goal, horizon, seed, discount=discount)
        outcome = run_episode(world, policy, on_step=lambda p, a, r: path.append(r.position))
        outcomes.append(outcome)
        blocked += sum(p == q for p, q in zip(path, path[1:]))
        periods.append(ending_period(path) if outcome.truncated else 0)
    return dict(success=mean(r.terminated for r in outcomes), reward=mean(r.total_reward for r in outcomes),
                steps=mean(r.steps for r in outcomes), optimal=mean(r.terminated and r.steps == shortest for r in outcomes),
                blocked=blocked / sum(r.steps for r in outcomes), stationary=mean(p == 1 for p in periods),
                cycle=mean(p > 1 for p in periods))


def ratio(n, d):
    return n / d if d else None


def prediction_counts(table, keys, truth, blocks):
    correct = blocked = hits = goals = predicted = tp = invalid = 0
    for key in keys:
        pos, end = table[key]
        actual, terminal = truth[key]
        correct += pos == actual
        blocked += actual == key[1]
        hits += actual == key[1] and pos == actual
        invalid += pos in blocks
        goals += terminal
        predicted += end
        tp += terminal and end
    return dict(correct=correct, accuracy=ratio(correct, len(keys)), blocked=blocked, blocked_correct=hits,
                blocked_accuracy=ratio(hits, blocked), goals=goals, predicted=predicted, tp=tp,
                precision=ratio(tp, predicted), recall=ratio(tp, goals), invalid=invalid,
                invalid_rate=ratio(invalid, len(keys)))


def compare(table, original, seen, truth, blocks):
    rows = []
    for category, keys in (("all", set(truth)), ("observed", seen), ("unobserved", truth.keys() - seen)):
        before = prediction_counts(original, keys, truth, blocks)
        after = prediction_counts(table, keys, truth, blocks)
        corrected = damaged = 0
        for k in keys:
            old = original[k][0] == truth[k][0]
            new = table[k][0] == truth[k][0]
            corrected += new and not old
            damaged += old and not new
        rows.append(dict(category=category, n=len(keys), corrected=corrected, damaged=damaged,
                         **after, **{"original_" + k: v for k, v in before.items()}))
    return rows


def retention_data():
    splits = defaultdict(list)
    with DATA.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                continue
            for key in ("obstacles", "goal", "position", "next_position", "terminated"):
                row[key] = ast.literal_eval(row[key])
            splits[row["split"]].append(row)
    return {name: tensors(rows, "map", "cpu") for name, rows in splits.items()}


@torch.inference_mode()
def retention(model, data):
    features, pos, terminal = data
    device = next(model.parameters()).device
    logits, ends = model(features.to(device))
    return logits.argmax(1).cpu() == pos, (ends.cpu() >= 0) == terminal


def outcomes(history):
    successes = sum(r["terminated"] for r in history)
    completed = successes + sum(r["truncated"] for r in history)
    return dict(completed=completed, goals=successes, success=ratio(successes, completed),
                cumulative_reward=sum(r["reward"] for r in history),
                blocked=ratio(sum(r["blocked"] for r in history), len(history)),
                first_goal=next((r["interaction"] for r in history if r["terminated"]), None))


def run(args, directory, weights, stream):
    writer = None
    paths = {s: SOURCE / f"map-{s}.pt" for s in args.sources}
    hashes = {p: digest(p) for p in paths.values()}
    sources = {s: WorldModel.load(p) for s, p in paths.items()}
    data = retention_data()
    original_scores = {(s, k): retention(m, d) for s, m in sources.items() for k, d in data.items()}
    config = Config(args.lr, args.capacity, args.batch, args.device)
    tables = defaultdict(list)
    for split, number, blocks, goal in layouts():
        if args.smoke and split == "fresh":
            break
        env = dict(split=split, layout=number, goal=goal)
        distance = shortest_path_length(GridWorld(goal=goal, obstacles=blocks))
        if distance is None:
            raise ValueError("Unreachable goal")
        tables["environments"].append(dict(**env, obstacles=blocks, shortest=distance))
        truth = {k: v for k, v in exact_table(blocks).items() if k[0] == goal}
        tables["exact"].append(dict(**env, **navigation(truth, goal, blocks, distance, args.eval_seeds)))
        for source_seed, source in sources.items():
            for seed in args.seeds:
                for method in METHODS:
                    labels = dict(**env, source=source_seed, seed=seed, method=method)
                    session = Session(source, method, goal, blocks, seed, config)
                    first = None
                    for budget in args.budgets:
                        session.advance(budget)
                        tick = dict(**labels, budget=budget, interactions=len(session.history),
                                    updates=session.updates, replay=len(session.replay),
                                    stored=len(session.memory), distinct=len(session.seen))
                        snapshot = session.table.copy()
                        scores = navigation(snapshot, goal, blocks, distance, args.eval_seeds)
                        if first is None and scores["success"] == 1:
                            first = budget
                        tables["snapshots"].append(dict(**tick, **scores))
                        tables["adaptation"].append(dict(**tick, **outcomes(session.history)))
                        for row in compare(snapshot, session.original, session.seen, truth, blocks):
                            tables["predictions"].append(dict(**tick, **row))
                    tables["recovery"].append(dict(**labels, first_perfect=first))
                    tag = f"{number}-{goal[0]}{goal[1]}-{source_seed}-{seed}"
                    for row in session.history:
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=[*labels, *row])
                            writer.writeheader()
                        writer.writerow(dict(**labels, **row))
                    metadata = dict(**labels, obstacles=blocks, interactions=len(session.history),
                                    source_hash=hashes[paths[source_seed]])
                    if method == "memory":
                        entries = [(p, a.name, *v) for (_, p, a), v in session.memory.items()]
                        (weights / f"{tag}.json").write_text(json.dumps(dict(**metadata, entries=entries)))
                    if method == "neural":
                        session.model.cpu().save(weights / f"{tag}.pt", seed, 0)
                        tables["models"].append(dict(**metadata, file=f"{tag}.pt", updates=session.updates))
                        for name, batch in data.items():
                            old, old_end = original_scores[source_seed, name]
                            new, new_end = retention(session.model, batch)
                            tables["retention"].append(dict(**labels, dataset=name, n=len(old),
                                original=old.sum().item()/len(old), accuracy=new.sum().item()/len(old),
                                corrected=(new & ~old).sum().item(), damaged=(old & ~new).sum().item(),
                                original_end=old_end.sum().item()/len(old), end=new_end.sum().item()/len(old)))
        if goal == (4, 0):
            print("Finished layout", number, flush=True)
    tables["hashes"] = [dict(file=p.name, before=h, after=digest(p)) for p, h in hashes.items()]
    if any(r["before"] != r["after"] for r in tables["hashes"]):
        raise RuntimeError("Source weights changed")
    for name, rows in tables.items():
        write_csv(directory / f"{name}.csv", rows)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sources", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--budgets", type=int, nargs="+", default=[0, 25, 100, 300])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(range(10000, 10005)))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--capacity", type=int, default=512)
    args = parser.parse_args()
    if args.smoke:
        args.sources, args.seeds = [0], [0]
    if len(args.budgets) < 2 or args.budgets != sorted(set(args.budgets)) or args.budgets[0] != 0:
        parser.error("Budgets must increase from zero to a positive final budget")
    for seeds in (args.sources, args.seeds, args.eval_seeds):
        if len(seeds) != len(set(seeds)):
            parser.error("Each seed list must contain distinct values")
    torch.set_num_threads(1)
    start = perf_counter()
    root, checkpoints = Path("results/online_world"), Path("checkpoints/online_world")
    number = 1
    while (root / str(number)).exists() or (checkpoints / str(number)).exists():
        number += 1
    directory, weights = root / str(number), checkpoints / str(number)
    directory.mkdir(parents=True)
    weights.mkdir(parents=True)
    (directory / "settings.json").write_text(json.dumps(dict(**vars(args), layout_seed=9300,
                                              horizon=5, discount=0.95), indent=2))
    print(directory, flush=True)
    with (directory / "interactions.csv").open("x", newline="", encoding="utf-8") as stream:
        run(args, directory, weights, stream)
    summarize(directory)
    print("Elapsed", perf_counter() - start)


if __name__ == "__main__":
    main()
