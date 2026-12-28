"""Postprocess a numbered run without touching its raw measurements."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import mean

from evaluate_action_masking import digest, ending_period
from evaluate_neural_transfer import write_csv
from summarize_online import groups, margins, summarize_predictions

ID = ("pair", "goal", "source", "seed", "method")
NAV = ("success", "reward", "steps", "optimal", "blocked", "stationary", "cycle")


def key(r):
    return tuple(r[k] for k in ID)


def outcomes(batch):
    return dict(actions=len(batch), goals=sum(r["terminated"] == "True" for r in batch),
                cumulative_reward=sum(float(r["reward"]) for r in batch),
                blocked=mean(r["blocked"] == "True" for r in batch),
                errors=sum(r["wrong"] == "True" for r in batch),
                first_goal=next((i for i, r in enumerate(batch, 1) if r["terminated"] == "True"), ""))


def episodes(history, lengths):
    for _, stream in groupby(history, lambda r: r["episode"]):
        batch = list(stream)
        last = batch[-1]
        success = last["terminated"] == "True"
        if not success and last["truncated"] != "True":
            continue
        path = [batch[0]["position"]] + [r["actual"] for r in batch]
        period = 0 if success else ending_period(path)
        optimal = ""
        if batch[0]["realized"] == last["realized"]:
            optimal = int(success and len(batch) == lengths[last["pair"], last["goal"], last["active"]])
        yield dict(episode=last["episode"], success=int(success), steps=len(batch),
                   reward=sum(float(r["reward"]) for r in batch), optimal=optimal,
                   stationary=int(period == 1), cycle=int(period > 1))


def summary(directory, retention_keys=("dataset",)):
    out = directory / "analysis"
    out.mkdir()

    def read(name):
        with (directory / (name + ".csv")).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def save(name, rows):
        write_csv(out / (name + ".csv"), rows)

    def stats(name, rows, keys, metrics):
        # Reuse the previous crossed summary with pair as the layout axis.
        values = [dict(r, layout=r["pair"]) for r in rows]
        result = margins(values, keys, metrics)
        save(name, [{k.replace("_layout_sd", "_pair_sd"): v for k, v in r.items()} for r in result])

    lengths = {(r["pair"], r["goal"], r["map"]): int(r["shortest"]) for r in read("maps")}
    probes = read("snapshots")
    stats("navigation", probes, ("method", "evaluation", "budget"), NAV)
    stats("seeds", probes, ("method", "evaluation", "budget", "source", "seed"), NAV)
    by_session = groups(probes, ID)
    first = []
    for identity, rows in by_session.items():
        for name in "AB":
            budget = next((r["budget"] for r in rows if r["evaluation"] == name
                           and float(r["success"]) == 1), "")
            first.append(dict(zip(ID, identity), evaluation=name, first_perfect=budget))
    save("first", first)
    phases, sessions, completed = [], [], []
    with (directory / "interactions.csv").open(newline="") as stream:
        for identity, batch in groupby(csv.DictReader(stream), key):
            labels = dict(zip(ID, identity))
            history = list(batch)
            ended = list(episodes(history, lengths))
            completed.extend(dict(**labels, **r) for r in ended)
            rates = {}
            for metric in ("success", "steps", "reward", "optimal", "stationary", "cycle"):
                valid = [r[metric] for r in ended if r[metric] != ""]
                rates[metric] = mean(valid) if valid else ""
            sessions.append(dict(**labels, **outcomes(history), **rates, completed=len(ended),
                                 switches=history[-1]["realized"]))
            for axis, map_field in (("phase", "requested"), ("realized", "active")):
                for number, segment in groupby(history, lambda r: r[axis]):
                    rows = list(segment)
                    start, stop = int(rows[0]["t"]), int(rows[-1]["t"]) + 1
                    name = rows[0][map_field]
                    # At a switch boundary weights still describe the preceding actions.
                    perfect = next((int(r["budget"]) - start for r in by_session[identity]
                                    if r["evaluation"] == name and start <= int(r["budget"]) <= stop
                                    and float(r["success"]) == 1), "")
                    phases.append(dict(**labels, axis=axis, number=number, map=name,
                                       start=start, stop=stop, first_perfect_offset=perfect,
                                       **outcomes(rows)))
    save("sessions", sessions)
    save("episodes", completed)
    save("phases", phases)
    stats("dynamic", sessions, ("method",), (*NAV, "goals", "cumulative_reward", "switches", "errors"))
    stats("dynamic_seeds", sessions, ("method", "source", "seed"), NAV)
    stats("phase_summary", phases, ("method", "axis", "number", "map"),
          ("actions", "goals", "cumulative_reward", "blocked", "first_goal", "first_perfect_offset"))
    retention = read("retention")
    stats("retention", retention, retention_keys,
          ("original", "accuracy", "corrected", "damaged", "original_end", "end"))
    preds = read("predictions")
    for r in preds:
        r["split"] = r["evaluation"]
    save("pooled", [{("evaluation" if k == "split" else k): v for k, v in row.items()}
                    for row in summarize_predictions(preds)])
    stats("prediction_means", preds, ("method", "evaluation", "budget", "category"),
          ("accuracy", "original_accuracy", "blocked_accuracy", "precision", "recall", "invalid_rate"))
    save("manifest", [dict(path=p.as_posix(), sha256=digest(p)) for p in sorted(out.iterdir())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    summary(Path("results/dynamic_world") / str(parser.parse_args().run))
