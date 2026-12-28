"""Milestone 10.2. Matched dynamic sessions with isolated static probes."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch

from continual_session import ContinualSession, FIELDS, NEURAL
from dynamic_gridworld import DynamicGridWorld, pairs
from dynamic_session import DynamicSession, inputs, predict
from evaluate_action_masking import digest
from evaluate_dynamic import manifest, save_snapshot
from evaluate_environment_changes import shortest_path_length
from evaluate_neural_transfer import write_csv
from evaluate_online_adaptation import compare, navigation, retention, retention_data
from evaluate_planning import exact_table, SOURCE
from gridworld import GridWorld
from model_based_planner import Planner
from online_world_model import Config
from world_model import GOALS, WorldModel


def fresh_pairs(count=6, seed=10200):
    excluded = {b for pair in pairs() for b in pair.values()}
    emitted = 0
    for pair in pairs(count + len(excluded), seed):
        if excluded.isdisjoint(pair.values()):
            yield pair
            emitted += 1
            if emitted == count:
                return


def run(args, directory, weights, stream):
    cfg = Config(args.lr, args.capacity, args.batch, args.device)
    paths = {s: SOURCE / f"map-{s}.pt" for s in args.sources}
    hashes = {s: digest(p) for s, p in paths.items()}
    models = {s: WorldModel.load(p) for s, p in paths.items()}
    data = retention_data()
    prior = {(s, k): retention(m, batch) for s, m in models.items() for k, batch in data.items()}
    rows = defaultdict(list)
    writer = None
    for number, maps in enumerate(fresh_pairs(args.pairs, args.layout_seed), 1):
        for goal in GOALS[:args.goals]:
            truth, distances, initial = {}, {}, {}
            for name, blocks in maps.items():
                truth[name] = {k: v for k, v in exact_table(blocks).items() if k[0] == goal}
                distances[name] = shortest_path_length(GridWorld(goal=goal, obstacles=blocks))
                rows["maps"].append(dict(pair=number, goal=goal, map=name, blocks=blocks,
                                         shortest=distances[name]))
                for s, model in models.items():
                    initial[s, name] = predict(model, goal, blocks, inputs(goal, blocks, "cpu"), {})
            groups = [(s, method) for s in models for method in (*NEURAL, 'memory', 'frozen')] + [(None, "exact")]
            for source, method in groups:
                for seed in args.seeds:
                    labels = dict(pair=number, goal=goal, source=source, seed=seed, method=method)
                    schedule = (0,) if method == "static" else args.schedule
                    w = DynamicGridWorld(goal, maps, schedule)
                    if method in NEURAL:
                        agent = ContinualSession(w, goal, method, seed, models[source], cfg, args.strength)
                    else:
                        agent = DynamicSession(w, goal, method, seed, models.get(source), cfg)
                    agent.planner = Planner(agent.planner.table, goal, args.horizon, seed, args.discount)
                    for budget in args.budgets:
                        agent.advance(budget)
                        if budget < args.budgets[-1]:
                            agent.prepare()
                        tag = dict(labels, pair=f"{method}-{number}") if method in NEURAL else labels
                        file = save_snapshot(agent, weights, tag, budget, hashes)
                        displacement = agent.displacement() if method in NEURAL else None
                        tick = dict(**labels, budget=budget, phase=w.phase, requested=w.requested,
                                    active=w.active, realized=w.realized, updates=agent.updates,
                                    stored=len(agent.memory), distinct=len(agent.seen),
                                    replay=len(agent.replay), file=file, displacement=displacement)
                        for name, blocks in maps.items():
                            tab = agent.snapshot(blocks)
                            scores = navigation(tab, goal, blocks, distances[name], args.eval_seeds,
                                                horizon=args.horizon, discount=args.discount)
                            rows["snapshots"].append(dict(**tick, evaluation=name, **scores))
                            seen = {(g, p, a) for b, g, p, a in agent.seen if b == blocks}
                            original = initial.get((source, name), truth[name])
                            for stats in compare(tab, original, seen, truth[name], blocks):
                                rows["predictions"].append(dict(**tick, evaluation=name, **stats))
                        if method in NEURAL and budget in (*args.schedule, args.budgets[-1]):
                            for split, batch in data.items():
                                old, old_end = prior[source, split]
                                new, new_end = retention(agent.model, batch)
                                rows["retention"].append(dict(**labels, budget=budget, dataset=split, n=len(old),
                                    original=old.sum().item()/len(old), accuracy=new.sum().item()/len(old),
                                    corrected=(new & ~old).sum().item(), damaged=(old & ~new).sum().item(),
                                    original_end=old_end.sum().item()/len(old), end=new_end.sum().item()/len(old)))
                    for event in w.events:
                        rows["switches"].append(dict(**labels, **event))
                    if method in NEURAL:
                        for record, metrics in zip(agent.history, agent.curve, strict=True):
                            record.update(zip(FIELDS, metrics))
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
    for name, default in dict(pairs=6, goals=3, layout_seed=10200, batch=32, capacity=512).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in dict(schedule=[0, 100, 200, 300], sources=[0, 1, 2], seeds=[0, 1],
                              budgets=[0, 100, 125, 200, 225, 300, 325, 400],
                              eval_seeds=list(range(10000, 10005))).items():
        parser.add_argument("--" + name.replace("_", "-"), nargs="+", type=int, default=default)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lambda", dest="strength", type=float, default=0.1)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()
    if args.smoke:
        args.pairs = args.goals = 1
        args.sources, args.seeds = [0], [0]
    if (not math.isfinite(args.strength) or args.strength < 0 or not set(args.schedule) <= set(args.budgets)
            or args.horizon < 1 or not 0 <= args.discount <= 1 or not math.isfinite(args.lr)
            or min(args.pairs, args.goals, args.batch, args.capacity, args.lr) <= 0 or args.goals > 3
            or args.budgets != sorted(set(args.budgets)) or args.budgets[0] != 0
            or args.schedule != sorted(set(args.schedule)) or args.schedule[0] != 0
            or len(args.schedule) < 2 or args.schedule[-1] >= args.budgets[-1]
            or any(len(set(seq)) != len(seq) for seq in (args.seeds, args.sources, args.eval_seeds))):
        parser.error("Check sizes, distinct seeds and increasing budgets and phase starts from zero")
    torch.set_num_threads(1)
    start = perf_counter()
    roots = [Path(base) / "continual_world" for base in ("results", "checkpoints")]
    n = 1
    while any((root / str(n)).exists() for root in roots):
        n += 1
    directory, weights = (root / str(n) for root in roots)
    directory.mkdir(parents=True)
    weights.mkdir(parents=True)
    print(directory, flush=True)
    settings = dict(**vars(args), torch=str(torch.__version__), threads=1)
    (directory / "settings.json").write_text(json.dumps(settings, indent=2))
    with (directory / "interactions.csv").open("x", newline="") as stream:
        run(args, directory, weights, stream)
    manifest(directory, weights)
    print("Elapsed", perf_counter() - start)


if __name__ == "__main__":
    main()
