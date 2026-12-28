"""Reconstruct the two offline demonstration cases from immutable run 2 artifacts."""

import argparse
import ast
import csv
import json
from pathlib import Path

import torch

from dynamic_gridworld import DynamicGridWorld
from dynamic_session import DynamicSession, inputs, predict
from evaluate_action_masking import digest
from gridworld import Action
from model_based_planner import Planner
from world_model import WorldModel, index

ROOT = Path("results/continual_world/2")
WEIGHTS = Path("checkpoints/continual_world/2")
PAGE = Path("demo.html")
MARKER = '<script id="traces" type="application/json">'
METHODS = ("frozen", "memory", "uniform", "anchor")
CASES = (("1", "0"), ("3", "2"))
GOAL = (4, 4)


def rows(name):
    with (ROOT / f"{name}.csv").open(newline="") as stream:
        yield from csv.DictReader(stream)


def selected(row):
    return ((row["pair"], row["source"]) in CASES and row["goal"] == str(GOAL)
            and row["seed"] == "0" and row["method"] in METHODS)


def record(case, method, history, source, checkpoints, settings):
    """Use true step-one predictions. Later neural steps use the latest saved weights."""
    world = DynamicGridWorld(GOAL, case, settings["schedule"])
    neural = method in ("uniform", "anchor")
    if not neural:
        agent = DynamicSession(world, GOAL, method, 0, source)
    frames = []
    for t, row in enumerate(history):
        world.prepare()
        position, active = world.position, world.active
        action = Action[row["action"]]
        dest, end = ast.literal_eval(row["before"])
        if neural:
            if t in settings["budgets"]:
                budget = t
                model = WorldModel.load(checkpoints[t])
                planners = {}
            if active not in planners:
                blocks = case[active]
                table = predict(model, GOAL, blocks, inputs(GOAL, blocks, "cpu"), {})
                planners[active] = Planner(table, GOAL, 5, 0)
            planner = planners[active]
            if t == budget and planner.table[GOAL, position, action] != (dest, end):
                raise ValueError(f"Checkpoint disagrees at {t}")
            path = (dest,) if end else (dest,) + planner.best(dest, 4)[0].positions
            result = world.step(action)
            actual, reward, done, timeout = (result.position, result.reward,
                                             result.terminated, result.truncated)
            if done or timeout:
                world.reset()
        else:
            agent.advance(t + 1)
            step = agent.history[-1]
            if step["action"] != action.name or step["before"] != (dest, end):
                raise ValueError(f"Planner disagrees at {t}")
            path = agent.planner.last_plan.positions
            actual, reward = step["actual"], step["reward"]
            done, timeout = step["terminated"], step["truncated"]
        expected = (int(row["t"]), row["active"], ast.literal_eval(row["position"]),
                    ast.literal_eval(row["actual"]), float(row["reward"]),
                    row["terminated"] == "True", row["truncated"] == "True")
        if (t, active, position, actual, reward, done, timeout) != expected:
            raise ValueError(f"GridWorld disagrees at {t}")
        frames.append([active, index(position), action.name, [index(p) for p in path],
                       index(actual), int(reward), int(end), int(timeout)])
    if len(frames) != settings["budgets"][-1]:
        raise ValueError("Incomplete recording")
    return frames


@torch.inference_mode()
def build():
    torch.set_num_threads(1)
    settings = json.loads((ROOT / "settings.json").read_text())
    histories = {(p, m): [] for p, _ in CASES for m in METHODS}
    files = {}
    for r in rows("snapshots"):
        if selected(r) and r["method"] in ("uniform", "anchor") and r["evaluation"] == "A":
            files.setdefault((r["pair"], r["method"]), {})[int(r["budget"])] = WEIGHTS / r["file"]
    manifest = {Path(r["path"]): r["sha256"] for r in rows("manifest")}
    used = [ROOT / name for name in ("interactions.csv", "snapshots.csv", "maps.csv",
                                     "settings.json", "sources.csv")]
    used.extend(p for snapshots in files.values() for p in snapshots.values())
    for path in used:
        if digest(path) != manifest[path]:
            raise ValueError(f"Artifact changed: {path}")
    for row in rows("interactions"):
        if selected(row):
            histories[row["pair"], row["method"]].append(row)
    sources = {r["source"]: r for r in rows("sources")}
    cases = []
    for pair, seed in CASES:
        maps = {r["map"]: ast.literal_eval(r["blocks"]) for r in rows("maps")
                if r["pair"] == pair and r["goal"] == str(GOAL)}
        path = Path(sources[seed]["path"])
        if digest(path) != sources[seed]["before"]:
            raise ValueError(f"Source changed: {path}")
        source = WorldModel.load(path)
        traces = {m: record(maps, m, histories[pair, m], source, files.get((pair, m)), settings)
                  for m in METHODS}
        cases.append(dict(pair=pair, source=seed, goal=index(GOAL), traces=traces,
                          maps={k: list(map(index, v)) for k, v in maps.items()}))
    return dict(cases=cases, budgets=settings["budgets"], schedule=settings["schedule"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    head, payload = PAGE.read_text(encoding="utf-8").split(MARKER)
    original, tail = payload.split("</script>", 1)
    data = build()
    if args.check:
        if json.loads(original) != data:
            raise ValueError("Embedded demo differs from reconstruction")
    else:
        encoded = json.dumps(data, separators=(",", ":"))
        PAGE.write_text(head + MARKER + encoded + "</script>" + tail, encoding="utf-8")
    print("Verified 2 cases, 4 methods and 3,200 actions against run 2")


if __name__ == "__main__":
    main()
