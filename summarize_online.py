"""Summaries of crossed adaptation runs. Each snapshot is one observation."""

import csv
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, stdev

from evaluate_neural_transfer import write_csv


def groups(rows, keys):
    batches = defaultdict(list)
    for row in rows:
        batches[tuple(row[k] for k in keys)].append(row)
    return batches


def margins(rows, keys, metrics):
    """Report variation across marginal means, one crossed axis at a time."""
    output = []
    for key, batch in groups(rows, keys).items():
        record = dict(zip(keys, key), sessions=len(batch))
        for metric in metrics:
            valid = [r for r in batch if r[metric] != ""]
            record[metric] = mean(float(r[metric]) for r in valid) if valid else None
            record[metric + "_n"] = len(valid)
            for axis in ("layout", "source", "seed"):
                if axis not in batch[0]:
                    continue
                means = [mean(float(r[metric]) for r in subset)
                         for subset in groups(valid, [axis]).values()]
                record[f"{metric}_{axis}_sd"] = stdev(means) if len(means) > 1 else None
        output.append(record)
    return output


def summarize_predictions(rows):
    keys = ("split", "method", "budget", "category")
    output = []
    for key, batch in groups(rows, keys).items():
        record = dict(zip(keys, key), sessions=len(batch))
        for field in ("n", "corrected", "damaged", "blocked", "goals"):
            record[field] = sum(int(r[field]) for r in batch)
        for prefix in ("", "original_"):
            for field in ("correct", "blocked_correct", "predicted", "tp", "invalid"):
                name = prefix + field
                record[name] = sum(int(r[name]) for r in batch)
            for metric, numerator, denominator in [
                ("accuracy", "correct", "n"), ("blocked_accuracy", "blocked_correct", "blocked"),
                ("precision", "tp", prefix + "predicted"), ("recall", "tp", "goals"),
                ("invalid_rate", "invalid", "n"),
            ]:
                total = record[denominator]
                record[prefix + metric] = record[prefix + numerator] / total if total else None
        output.append(record)
    return output


def diagnostic_rows(stream):
    keys = ("source", "seed", "method")
    for key, batch in groupby(csv.DictReader(stream), lambda r: tuple(r[k] for k in keys)):
        steps = list(batch)
        if steps[0]["split"] != "diagnostic":
            continue
        down = [i for i, r in enumerate(steps) if r["position"] == "(0, 0)" and r["action"] == "DOWN"]
        first = steps[down[0]] if down else {}
        following = steps[down[0] + 1] if down and down[0] + 1 < len(steps) else {}
        yield dict(zip(keys, key), down_attempts=len(down), repeats=max(0, len(down) - 1),
                   first_down=first.get("interaction"), original=first.get("original"),
                   before=first.get("before"), actual=first.get("actual"), after=first.get("after"),
                   following_action=following.get("action"),
                   first_escape=next((r["interaction"] for r in steps if r["actual"] != "(0, 0)"), None),
                   first_goal=next((r["interaction"] for r in steps if r["terminated"] == "True"), None))


def summarize(directory: Path):
    def read(name):
        with (directory / f"{name}.csv").open(newline="") as file:
            return list(csv.DictReader(file))

    keys = ("split", "method", "budget")
    metrics = ("success", "reward", "steps", "optimal", "blocked", "stationary", "cycle")
    snapshots = read("snapshots")
    write_csv(directory / "summary.csv", margins(snapshots, keys, metrics))
    write_csv(directory / "seeds.csv", margins(snapshots, (*keys, "source", "seed"), metrics))
    write_csv(directory / "exact_summary.csv", margins(read("exact"), ("split",), metrics))
    write_csv(directory / "adaptation_summary.csv", margins(read("adaptation"), keys,
              ("completed", "goals", "success", "cumulative_reward", "blocked", "distinct", "stored")))
    write_csv(directory / "prediction_summary.csv", summarize_predictions(read("predictions")))
    write_csv(directory / "retention_summary.csv", margins(read("retention"), ("split", "dataset"),
              ("original", "accuracy", "corrected", "damaged", "original_end", "end")))
    with (directory / "interactions.csv").open(newline="") as stream:
        write_csv(directory / "diagnostic.csv", list(diagnostic_rows(stream)))
