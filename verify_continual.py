"""Read-only reconstruction of Milestone 10.2 measurements. No optimizer."""

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter, deque
from functools import lru_cache
from itertools import groupby
from math import isclose
from pathlib import Path

import torch

from continual_session import NEURAL, penalty
from dynamic_gridworld import DynamicGridWorld
from dynamic_session import inputs, predict
from evaluate_action_masking import digest
from evaluate_online_adaptation import compare, navigation, retention, retention_data
from evaluate_planning import exact_table
from gridworld import Action
from summarize_dynamic import key
from verify_dynamic import load_memory, verify_manifest
from world_model import WorldModel

literal = lru_cache(maxsize=512)(ast.literal_eval)


def read(root, name):
    with (root / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def check(row, expected):
    for field, value in expected.items():
        actual = row[field]
        if value is None:
            ok = actual == ""
        elif isinstance(value, (int, float)):
            ok = isclose(float(actual), value, rel_tol=1e-6, abs_tol=1e-8)
        else:
            ok = actual == str(value)
        if not ok:
            raise ValueError(f"{key(row)} {field}: {actual} != {value}")


def check_trajectory(history, settings, goal, maps):
    """Replay recorded actions, without using stored map or transition labels to step."""
    method = history[0]["method"]
    schedule = [0] if method == "static" else settings["schedule"]
    world = DynamicGridWorld(goal, maps, schedule)
    if len(history) != settings["budgets"][-1]:
        raise ValueError("Incomplete trajectory")
    contexts = deque(maxlen=settings["capacity"])
    counts = Counter()
    for i, row in enumerate(history):
        world.prepare()
        check(row, dict(t=i, position=world.position, phase=world.phase, active=world.active,
                        requested=world.requested, realized=world.realized))
        outcome = world.step(Action[row["action"]])
        check(row, dict(actual=outcome.position, reward=outcome.reward, step=world.step_count,
                        terminated=str(outcome.terminated), truncated=str(outcome.truncated)))
        if method in NEURAL:
            check(row, dict(updates=i + 1, replay=min(i + 1, settings["capacity"])))
            size = min(i + 1, settings["batch"], settings["capacity"])
            if int(row["batch_A"]) + int(row["batch_B"]) != size or not int(row["batch_" + world.active]):
                raise ValueError("Invalid replay composition")
            available = {m: counts[m] + int(m == world.active) for m in "AB"}
            for m in "AB":
                if int(row["batch_" + m]) > available[m]:
                    raise ValueError("Batch requires more examples than actually observed")
            if method in ("balanced", "combined") and min(available.values()):
                target_a = size // 2 + int(size % 2 and world.active == "A")
                short_a = max(0, target_a - available["A"])
                short_b = max(0, size - target_a - available["B"])
                check(row, dict(short_A=short_a, short_B=short_b, fallback_A=short_b,
                                fallback_B=short_a, batch_A=target_a - short_a + short_b))
            if len(contexts) == contexts.maxlen:
                counts[contexts[0]] -= 1
            contexts.append(world.active)
            counts[world.active] += 1
            coefficient = settings["strength"] if method in ("anchor", "combined") else 0
            check(row, dict(weighted=coefficient * float(row["penalty"]),
                            total=float(row["prediction_loss"]) + float(row["weighted"])))
        if outcome.terminated or outcome.truncated:
            world.reset()
    return world.events


def verify(number):
    torch.set_num_threads(1)
    root = Path("results/continual_world") / str(number)
    weights = Path("checkpoints/continual_world") / str(number)
    verify_manifest(root / "manifest.csv")
    for sub in ("analysis", "paired"):
        if (root / sub).exists():
            verify_manifest(root / sub / "manifest.csv")
    settings = json.loads((root / "settings.json").read_text())
    maps = {(r["pair"], r["goal"], r["map"]): (literal(r["blocks"]), int(r["shortest"]))
            for r in read(root, "maps")}
    sources = {}
    for r in read(root, "sources"):
        path = Path(r["path"])
        if not digest(path) == r["before"] == r["after"]:
            raise ValueError(f"Source changed: {path}")
        sources[r["source"]] = WorldModel.load(path)
    data = retention_data()
    prior = {(s, k): retention(m, batch) for s, m in sources.items() for k, batch in data.items()}
    probes = {(key(r), int(r["budget"]), r["evaluation"]): r for r in read(root, "snapshots")}
    snapshots_at_switch = {k: r["file"] for (k, t, name), r in probes.items()
                           if t == settings["schedule"][1] and name == "A"}
    preds = {(key(r), int(r["budget"]), r["evaluation"], r["category"]): r
             for r in read(root, "predictions")}
    scores = {(key(r), int(r["budget"]), r["dataset"]): r for r in read(root, "retention")}
    switches = {(key(r), int(r["phase"])): r for r in read(root, "switches")}
    totals = Counter()
    prefixes = {}
    files = set()

    @lru_cache(None)
    def truth(blocks, goal):
        return {k: v for k, v in exact_table(blocks).items() if k[0] == goal}

    @lru_cache(None)
    def initial(source, blocks, goal):
        if source == "":
            return truth(blocks, goal)
        return predict(sources[source], goal, blocks, inputs(goal, blocks, "cpu"), {})

    with (root / "interactions.csv").open(newline="") as f:
        for identity, batch in groupby(csv.DictReader(f), key):
            history = list(batch)
            pair, target, source, seed, method = identity
            goal = literal(target)
            layouts = {name: maps[pair, target, name][0] for name in "AB"}
            events = check_trajectory(history, settings, goal, layouts)
            for event in events:
                check(switches.pop((identity, event["phase"])), event)
            totals["sessions"] += 1
            totals["actions"] += len(history)
            if method in NEURAL:
                totals["updates"] += len(history)
                # Compare all logged fields except the treatment label before switching.
                start = settings["schedule"][1]
                logs = [{k: v for k, v in row.items() if k != "method"} for row in history[:start]]
                prefix = hashlib.sha256(json.dumps(logs).encode()).digest()
                group = (*identity[:-1], method in ("anchor", "combined"))
                if method in ("uniform", "anchor"):
                    prefixes[group] = prefix
                elif prefixes[group] != prefix:
                    raise ValueError(f"Pre-switch trajectory differs: {identity}")
                else:
                    totals["prefix_matches"] += 1
            seen = {"A": set(), "B": set()}
            last = 0
            for t in settings["budgets"]:
                for row in history[last:t]:
                    seen[row["active"]].add((goal, literal(row["position"]), Action[row["action"]]))
                last = t
                file = probes[identity, t, "A"]["file"]
                model, memory = sources.get(source), {}
                if method in NEURAL:
                    model = WorldModel.load(weights / file)
                    if t == settings["schedule"][1] and method in ("balanced", "combined", "static"):
                        baseline = "anchor" if method == "combined" else "uniform"
                        ref_id = (*identity[:-1], baseline)
                        ref_file = snapshots_at_switch[ref_id]
                        ref = WorldModel.load(weights / ref_file)
                        if any(not torch.equal(a, b) for a, b in zip(model.parameters(), ref.parameters())):
                            raise ValueError(f"Different weights at the first switch: {identity}")
                        totals["weight_matches"] += 1
                elif method == "memory":
                    memory = load_memory(weights / file)
                if file:
                    files.add(file)
                for name in "AB":
                    blocks, length = maps[pair, target, name]
                    probe = probes.pop((identity, t, name))
                    expected = truth(blocks, goal)
                    table = expected if method == "exact" else predict(
                        model, goal, blocks, inputs(goal, blocks, "cpu"), memory)
                    check(probe, navigation(table, goal, blocks, length, settings["eval_seeds"],
                                            horizon=settings["horizon"], discount=settings["discount"]))
                    check(probe, dict(file=file, stored=len(memory), distinct=sum(map(len, seen.values()))))
                    if method in NEURAL:
                        dist = penalty(model, tuple(sources[source].parameters())).sqrt().item()
                        check(probe, dict(displacement=dist, updates=t))
                    totals["navigation"] += 1
                    for stats in compare(table, initial(source, blocks, goal), seen[name], expected, blocks):
                        check(preds.pop((identity, t, name, stats["category"])), stats)
                        totals["predictions"] += 1
                if method in NEURAL and t in (*settings["schedule"], settings["budgets"][-1]):
                    for split, dataset in data.items():
                        old, old_end = prior[source, split]
                        new, new_end = retention(model, dataset)
                        check(scores.pop((identity, t, split)), dict(n=len(old),
                              original=old.sum().item()/len(old), accuracy=new.sum().item()/len(old),
                              original_end=old_end.sum().item()/len(old), end=new_end.sum().item()/len(old),
                              corrected=(new & ~old).sum().item(), damaged=(~new & old).sum().item()))
                        totals["retention"] += 1
    expected_sessions = (settings["pairs"] * settings["goals"] * len(settings["seeds"])
                         * (7 * len(sources) + 1))
    if (totals["sessions"] != expected_sessions or probes or preds or scores or switches
            or files != {p.name for p in weights.iterdir()}):
        raise ValueError("Incomplete artifact coverage")
    print("Reconstructed", dict(totals), "files", len(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    verify(parser.parse_args().run)
