"""Matched contrasts and exact position-set comparisons from saved checkpoints."""

import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import torch

from continual_session import NEURAL
from dynamic_session import inputs, predict
from evaluate_action_masking import digest
from evaluate_neural_transfer import write_csv
from evaluate_planning import exact_table
from summarize_dynamic import ID, NAV, key, margins, summary
from verify_continual import literal, read
from verify_dynamic import verify_manifest
from world_model import WorldModel


def changes(pre, a, ab, aba, b0, b1, n_a, n_b):
    """All sets contain the correctly predicted position keys on the same map."""
    gained = a - pre
    lost = a - ab
    lost_new = gained & lost
    return dict(a_n=n_a, b_n=n_b, acquired=len(gained), damaged=len(lost),
                lost_acquired=len(lost_new), restored=len(lost & aba),
                restored_acquired=len(lost_new & aba), a_new=len(ab - a),
                a_backward=(len(ab) - len(a)) / n_a, a_return=(len(aba) - len(ab)) / n_a,
                b_positive=len(b1 - b0), b_negative=len(b0 - b1),
                b_forward=(len(b1) - len(b0)) / n_b)


def contrasts(rows, metrics):
    """Paired raw differences and factorial effects. Preserve the unit of pairing."""
    sessions = defaultdict(dict)
    for row in rows:
        sessions[key(row)[:-1]][row["method"]] = row
    for identity, methods in sessions.items():
        def difference(name, weights):
            result = dict(zip(ID[:-1], identity), contrast=name)
            for metric in metrics:
                values = [methods[m][metric] for m in weights]
                result[metric] = (sum(float(v) * w for v, w in zip(values, weights.values()))
                                  if "" not in values else "")
            return result

        for method in NEURAL[1:]:
            yield difference(method, {method: 1, "uniform": -1})
        # Averaged simple effects and the difference of simple effects.
        yield difference("replay_effect", dict(balanced=.5, uniform=-.5, combined=.5, anchor=-.5))
        yield difference("anchor_effect", dict(anchor=.5, uniform=-.5, combined=.5, balanced=-.5))
        yield difference("interaction", dict(combined=1, balanced=-1, anchor=-1, uniform=1))


def summarize(number):
    torch.set_num_threads(1)
    root = Path("results/continual_world") / str(number)
    weights = Path("checkpoints/continual_world") / str(number)
    verify_manifest(root / "manifest.csv")
    summary(root, retention_keys=("method", "budget", "dataset"))
    out = root / "paired"
    out.mkdir()
    settings = json.loads((root / "settings.json").read_text())
    switches = settings["schedule"][1:]
    end = settings["budgets"][-1]
    t1, t2, t3 = (switches + [end] * 3)[:3]
    maps = {(r["pair"], r["map"]): literal(r["blocks"]) for r in read(root, "maps")}
    snapshots = {(key(r), int(r["budget"]), r["evaluation"]): r for r in read(root, "snapshots")}
    prior = {(key(r), int(r["budget"]), r["dataset"]): r for r in read(root, "retention")}

    @lru_cache(None)
    def labels(blocks, goal):
        return {k: v for k, v in exact_table(blocks).items() if k[0] == goal}

    rows = []
    for session in read(root / "analysis", "sessions"):
        identity = key(session)
        if session["method"] not in NEURAL:
            continue
        goal = literal(session["goal"])
        record = dict(zip(ID, identity))
        record.update({k: session[k] for k in (*NAV, "goals", "cumulative_reward")})
        correct = {}
        counts = {}
        for budget in sorted({0, t1, t2, t3}):
            model = WorldModel.load(weights / snapshots[identity, budget, "A"]["file"])
            for name in "AB":
                if name == "B" and budget > t1:
                    continue
                blocks = maps[session["pair"], name]
                truth = labels(blocks, goal)
                tab = predict(model, goal, blocks, inputs(goal, blocks, "cpu"), {})
                counts[name] = len(truth)
                correct[name, budget] = {k for k in truth if truth[k][0] == tab[k][0]}
        record.update(changes(*(correct["A", t] for t in (0, t1, t2, t3)),
                              correct["B", 0], correct["B", t1], counts["A"], counts["B"]))

        def success(name, t):
            return float(snapshots[identity, t, name]["success"])

        record.update(a_nav_backward=success("A", t2) - success("A", t1),
                      a_nav_return=success("A", t3) - success("A", t2),
                      b_nav_forward=success("B", t1) - success("B", 0),
                      final_a=success("A", end), final_b=success("B", end),
                      displacement=snapshots[identity, end, "A"]["displacement"])
        for split in ("train", "validation"):
            for t in (*settings["schedule"], end):
                record[f"{split}_{t}"] = prior[identity, t, split]["accuracy"]
        rows.append(record)

    metrics = [k for k in rows[0] if k not in ID and k not in ("a_n", "b_n")]
    for name, batch, axis in (("transfer", rows, "method"),
                              ("contrasts", list(contrasts(rows, metrics)), "contrast")):
        write_csv(out / f"{name}.csv", batch)
        estimates = margins([dict(r, layout=r["pair"]) for r in batch], (axis,), metrics)
        write_csv(out / f"{name}_summary.csv",
                  [{k.replace("_layout_sd", "_pair_sd"): v for k, v in r.items()} for r in estimates])

    # First recorded timeout per method. Include the entire episode, even across switches.
    examples = {}
    with (root / "interactions.csv").open(newline="") as stream:
        for identity, batch in groupby(csv.DictReader(stream), key):
            method = identity[-1]
            if method in examples:
                continue
            for _, episode in groupby(batch, lambda r: r["episode"]):
                steps = list(episode)
                if steps[-1]["truncated"] == "True":
                    examples[method] = steps
                    break
    write_csv(out / "failures.csv", [r for episode in examples.values() for r in episode])
    write_csv(out / "manifest.csv", [dict(path=p.as_posix(), sha256=digest(p))
                                     for p in sorted(out.iterdir())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    summarize(parser.parse_args().run)
