"""Verify manifests and reconstruct static evaluation from saved artifacts only."""

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from dynamic_session import inputs, predict
from evaluate_action_masking import digest
from evaluate_online_adaptation import navigation
from evaluate_planning import exact_table
from gridworld import Action
from world_model import WorldModel


def verify_manifest(path):
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if digest(Path(r["path"])) != r["sha256"]:
                raise ValueError(f"Checksum mismatch for {r['path']}")


def load_memory(path):
    return {(tuple(map(tuple, b)), tuple(g), tuple(s), Action[a]): (tuple(p), v, t)
            for b, g, s, a, p, v, t in json.loads(path.read_text())["entries"]}


def verify(number):
    torch.set_num_threads(1)
    root = Path("results/dynamic_world") / str(number)
    weights = Path("checkpoints/dynamic_world") / str(number)
    verify_manifest(root / "manifest.csv")
    verify_manifest(root / "analysis/manifest.csv")

    def read(name):
        with (root / (name + ".csv")).open(newline="") as f:
            return list(csv.DictReader(f))

    settings = json.loads((root / "settings.json").read_text())
    maps = {(r["pair"], r["goal"], r["map"]): (ast.literal_eval(r["blocks"]), int(r["shortest"]))
            for r in read("maps")}
    sources = {}
    for r in read("sources"):
        path = Path(r["path"])
        if not digest(path) == r["before"] == r["after"]:
            raise ValueError(f"Source changed: {path}")
        sources[r["source"]] = WorldModel.load(path)
    checked = set()
    correct = defaultdict(dict)
    for r in read("snapshots"):
        if not r["file"]:
            continue
        path = weights / r["file"]
        goal = ast.literal_eval(r["goal"])
        b, length = maps[r["pair"], r["goal"], r["evaluation"]]
        if r["method"] == "memory":
            model, memory = sources[r["source"]], load_memory(path)
        else:
            model, memory = WorldModel.load(path), {}
        table = predict(model, goal, b, inputs(goal, b, "cpu"), memory)
        if r["method"] == "neural" and r["evaluation"] == "A":
            identity = r["pair"], goal, r["source"], r["seed"]
            truth = exact_table(b)
            correct[identity][int(r["budget"])] = {
                k for k in table if k in truth and truth[k][0] == table[k][0]
            }
        scores = navigation(table, goal, b, length, settings["eval_seeds"])
        for metric, value in scores.items():
            if value != float(r[metric]):
                raise ValueError(f"Mismatch: {path}, map {r['evaluation']}, {metric}")
        checked.add((path, r["evaluation"]))
    expected = {(p, m) for p in weights.iterdir() for m in "AB"}
    if checked != expected:
        raise ValueError("Incomplete checkpoint coverage")
    print(f"Verified both manifests, sources and {len(checked)} checkpoint/map evaluations")
    if settings["schedule"] == [0, 100, 200, 300] and {0, 100, 200, 300} <= set(settings["budgets"]):
        totals = Counter()
        for measurements in correct.values():
            original, a, ab, aba = (measurements[t] for t in (0, 100, 200, 300))
            lost_gains = a - original - ab
            totals.update(gained=len(a - original), lost_gains=len(lost_gains),
                          restored=len(lost_gains & aba), lost=len(a - ab), new=len(ab - a))
        print("Paired A position predictions at global boundaries", dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    verify(parser.parse_args().run)
