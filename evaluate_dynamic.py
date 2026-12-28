"""Milestone 10.1. Matched dynamic sessions with isolated static probes."""

import argparse
import csv
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch

from dynamic_gridworld import DynamicGridWorld, pairs
from dynamic_session import DynamicSession, inputs, predict
from evaluate_action_masking import digest
from evaluate_environment_changes import shortest_path_length
from evaluate_neural_transfer import write_csv
from evaluate_online_adaptation import compare, navigation, retention, retention_data
from evaluate_planning import exact_table, SOURCE
from gridworld import GridWorld
from online_world_model import Config, METHODS
from world_model import GOALS, WorldModel


def save_snapshot(agent, folder, labels, budget, hashes):
    if agent.method not in ("memory", "neural"):
        return ""
    stem = f"{labels['pair']}-{GOALS.index(agent.goal)}-{labels['source']}-{labels['seed']}-{budget}"
    metadata = dict(**labels, budget=budget, maps=agent.world.maps,
                    source_hash=hashes[labels["source"]], active=agent.world.active)
    if agent.method == "neural":
        path = folder / (stem + ".pt")
        deepcopy(agent.model).cpu().save(path, labels["seed"], 0)
    else:
        path = folder / (stem + ".json")
        entries = [(b, g, s, a.name, *v) for (b, g, s, a), v in agent.memory.items()]
        path.write_text(json.dumps(dict(**metadata, entries=entries)))
    return path.name


def manifest(directory, weights):
    rows = [dict(path=p.as_posix(), sha256=digest(p)) for root in (directory, weights)
            for p in sorted(root.iterdir()) if p.is_file() and p.name != "manifest.csv"]
    write_csv(directory / "manifest.csv", rows)


def run(args, directory, weights, stream):
    cfg = Config(args.lr, args.capacity, args.batch, args.device)
    paths = {s: SOURCE / f"map-{s}.pt" for s in args.sources}
    hashes = {s: digest(p) for s, p in paths.items()}
    models = {s: WorldModel.load(p) for s, p in paths.items()}
    data = retention_data()
    prior = {(s, k): retention(m, batch) for s, m in models.items() for k, batch in data.items()}
    rows = defaultdict(list)
    writer = None
    for number, maps in enumerate(pairs(args.pairs, args.layout_seed), 1):
        for goal in GOALS[:args.goals]:
            truth, distances, initial = {}, {}, {}
            for name, blocks in maps.items():
                truth[name] = {k: v for k, v in exact_table(blocks).items() if k[0] == goal}
                distances[name] = shortest_path_length(GridWorld(goal=goal, obstacles=blocks))
                rows["maps"].append(dict(pair=number, goal=goal, map=name, blocks=blocks,
                                         shortest=distances[name]))
                for s, model in models.items():
                    initial[s, name] = predict(model, goal, blocks, inputs(goal, blocks, "cpu"), {})
            groups = [(s, method) for s in models for method in METHODS] + [(None, "exact")]
            for source, method in groups:
                for seed in args.seeds:
                    labels = dict(pair=number, goal=goal, source=source, seed=seed, method=method)
                    w = DynamicGridWorld(goal, maps, args.schedule)
                    agent = DynamicSession(w, goal, method, seed, models.get(source), cfg)
                    for budget in args.budgets:
                        agent.advance(budget)
                        if budget < args.budgets[-1]:
                            agent.prepare()
                        file = save_snapshot(agent, weights, labels, budget, hashes)
                        tick = dict(**labels, budget=budget, phase=w.phase, requested=w.requested,
                                    active=w.active, realized=w.realized, updates=agent.updates,
                                    stored=len(agent.memory), distinct=len(agent.seen),
                                    replay=len(agent.replay), file=file)
                        for name, blocks in maps.items():
                            tab = agent.snapshot(blocks)
                            scores = navigation(tab, goal, blocks, distances[name], args.eval_seeds)
                            rows["snapshots"].append(dict(**tick, evaluation=name, **scores))
                            seen = {(g, p, a) for b, g, p, a in agent.seen if b == blocks}
                            original = initial.get((source, name), truth[name])
                            for stats in compare(tab, original, seen, truth[name], blocks):
                                rows["predictions"].append(dict(**tick, evaluation=name, **stats))
                    if method == "neural":
                        for split, batch in data.items():
                            old, old_end = prior[source, split]
                            new, new_end = retention(agent.model, batch)
                            rows["retention"].append(dict(**labels, dataset=split, n=len(old),
                                original=old.sum().item()/len(old), accuracy=new.sum().item()/len(old),
                                corrected=(new & ~old).sum().item(), damaged=(old & ~new).sum().item(),
                                original_end=old_end.sum().item()/len(old), end=new_end.sum().item()/len(old)))
                    for event in w.events:
                        rows["switches"].append(dict(**labels, **event))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=[*labels, *agent.history[0]])
                        writer.writeheader()
                    writer.writerows(dict(**labels, **r) for r in agent.history)
        print("Completed pair", number, flush=True)
    for s, path in paths.items():
        after = digest(path)
        if after != hashes[s]:
            raise RuntimeError("Source checkpoint changed")
        rows["sources"].append(dict(source=s, path=path.as_posix(), before=hashes[s], after=after))
    for name, batch in rows.items():
        write_csv(directory / f"{name}.csv", batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    for name, default in dict(pairs=6, goals=3, layout_seed=10100, batch=32, capacity=512).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in dict(schedule=[0, 100, 200, 300], sources=[0, 1, 2], seeds=[0, 1],
                              budgets=[0, 100, 125, 200, 225, 300, 325, 400],
                              eval_seeds=list(range(10000, 10005))).items():
        parser.add_argument("--" + name.replace("_", "-"), nargs="+", type=int, default=default)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()
    if args.smoke:
        args.pairs = args.goals = 1
        args.sources, args.seeds = [0], [0]
    if (min(args.pairs, args.goals, args.batch, args.capacity, args.lr) <= 0 or args.goals > 3
            or args.budgets != sorted(set(args.budgets)) or args.budgets[0] != 0
            or args.schedule != sorted(set(args.schedule)) or args.schedule[0] != 0
            or len(args.schedule) < 2 or args.schedule[-1] >= args.budgets[-1]
            or any(len(set(seq)) != len(seq) for seq in (args.seeds, args.sources, args.eval_seeds))):
        parser.error("Check sizes, distinct seeds and increasing budgets and phase starts from zero")
    torch.set_num_threads(1)
    start = perf_counter()
    roots = [Path(base) / "dynamic_world" for base in ("results", "checkpoints")]
    n = 1
    while any((root / str(n)).exists() for root in roots):
        n += 1
    directory, weights = (root / str(n) for root in roots)
    directory.mkdir(parents=True)
    weights.mkdir(parents=True)
    print(directory, flush=True)
    settings = dict(**vars(args), discount=0.95, horizon=5, torch=str(torch.__version__), threads=1)
    (directory / "settings.json").write_text(json.dumps(settings, indent=2))
    with (directory / "interactions.csv").open("x", newline="") as stream:
        run(args, directory, weights, stream)
    manifest(directory, weights)
    print("Elapsed", perf_counter() - start)


if __name__ == "__main__":
    main()
