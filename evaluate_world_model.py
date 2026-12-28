"""Evaluate one-step predictions and open-loop random action sequences."""

from collections import Counter, defaultdict
from itertools import product
from random import Random
from statistics import mean, stdev

import torch

from gridworld import Action, GridWorld
from evaluate_neural_transfer import write_csv as write
from world_model import ACTIONS, CELLS, GOALS, WorldModel, encode, predicted_reward

HORIZONS = (1, 3, 5, 10)


@torch.inference_mode()
def predictions(model, blocks):
    """Cache all possible inputs, including invalid predicted positions."""
    keys = list(product(GOALS, CELLS, ACTIONS))
    if isinstance(model, str):
        table = {}
        for goal, pos, action in keys:
            dest = pos
            if model == "boundary":
                row, col = pos[0] + action.value[0], pos[1] + action.value[1]
                if 0 <= row < 5 and 0 <= col < 5:
                    dest = row, col
            table[goal, pos, action] = dest, dest == goal
        return table
    inputs = [encode(p, g, a, blocks, model.representation) for g, p, a in keys]
    logits, ends = model(torch.tensor(inputs))
    return {key: (CELLS[i], end) for key, i, end in
            zip(keys, logits.argmax(1).tolist(), (ends >= 0).tolist())}


def one_step(rows, table, failures, labels):
    counts = Counter()
    examples = set()
    for row in rows:
        dest, end = table[row["goal"], row["position"], Action[row["action"]]]
        actual = row["terminated"]
        blocked = row["next_position"] == row["position"]
        correct = dest == row["next_position"]
        invalid = dest in row["obstacles"]
        inconsistent = end != (dest == row["goal"])
        counts.update(n=1, correct=correct, blocked=blocked, blocked_correct=blocked and correct,
                      moves=not blocked, move_correct=not blocked and correct, goals=actual,
                      predicted_goals=end, tp=actual and end, fp=end and not actual,
                      fn=actual and not end, invalid=invalid, inconsistent=inconsistent,
                      reward_correct=predicted_reward(end) == row["reward"])
        for kind, flag in (("invalid", invalid), ("inconsistent", inconsistent),
                           ("position", not correct), ("termination", end != actual)):
            if flag and kind not in examples:
                examples.add(kind)
                failures.append(dict(**labels, kind=kind, goal=row["goal"], start=row["position"],
                                     actions=row["action"], actual=(row["next_position"], actual),
                                     predicted=(dest, end)))
    return counts


def sequences(layout, seed, count):
    """Draw starts and actions independently of both policies and predictions."""
    _, number, blocks = layout
    rng = Random(f"{seed}-{number}")
    for goal in GOALS:
        starts = [p for p in CELLS if p != goal and p not in blocks]
        for _ in range(count):
            start = rng.choice(starts)
            actions = rng.choices(ACTIONS, k=max(HORIZONS))
            world = GridWorld(start=start, goal=goal, obstacles=blocks)
            actual = []
            for action in actions:
                if not world.terminated:
                    world.step(action)
                actual.append((world.position, world.terminated))
            yield goal, start, actions, actual


def imagine(table, goal, start, actions):
    position, ended = start, False
    path = []
    for action in actions:
        if not ended:
            position, ended = table[goal, position, action]
        path.append((position, ended))
    return path


def rollouts(trials, table, blocks, failures, labels):
    counts = {h: Counter() for h in HORIZONS}
    recorded = False
    for goal, start, actions, actual in trials:
        path = imagine(table, goal, start, actions)
        first = 0
        premature = missed = False
        for step, (truth, prediction) in enumerate(zip(actual, path), 1):
            if not first and truth != prediction:
                first = step
            premature |= prediction[1] and not truth[1]
            missed |= truth[1] and not prediction[1]
            if step in counts:
                counts[step].update(n=1, correct=truth[0] == prediction[0], exact=not first,
                                    invalid=prediction[0] in blocks, early=premature, missed=missed,
                                    actual_ended=truth[1], predicted_ended=prediction[1],
                                    mismatches=bool(first), first_sum=first)
                counts[step][f"first_{first or 'none'}"] += 1
        if first and not recorded:
            recorded = True
            failures.append(dict(**labels, kind="rollout", goal=goal, start=start,
                                 actions=" ".join(a.name for a in actions), actual=actual, predicted=path))
    return counts


def rates(c, horizon):
    result = dict(accuracy=c["correct"] / c["n"], invalid_rate=c["invalid"] / c["n"])
    if horizon:
        result.update(trajectory=c["exact"] / c["n"], premature_rate=c["early"] / c["n"],
                      missed_rate=c["missed"] / c["n"],
                      first_mismatch=c["first_sum"] / c["mismatches"] if c["mismatches"] else None)
    else:
        result.update(blocked_accuracy=c["blocked_correct"] / c["blocked"],
                      move_accuracy=c["move_correct"] / c["moves"],
                      precision=c["tp"] / c["predicted_goals"] if c["predicted_goals"] else None,
                      recall=c["tp"] / c["goals"], reward_accuracy=c["reward_correct"] / c["n"],
                      inconsistency_rate=c["inconsistent"] / c["n"])
    return result


def evaluate_all(directory, maps, rows, paths, seed, count):
    datasets = defaultdict(list)
    for row in rows:
        datasets[row["layout"]].append(row)
    models = [(name, None, name) for name in ("stationary", "boundary")]
    models.extend((name, s, WorldModel.load(path)) for name, s, path in paths)
    measurements, failures = [], []
    totals = defaultdict(Counter)
    for layout in maps:
        split, number, blocks = layout
        trials = list(sequences(layout, seed, count))
        for name, s, model in models:
            labels = dict(split=split, layout=number, model=name, seed=s)
            table = predictions(model, blocks)
            scores = rollouts(trials, table, blocks, failures, labels)
            scores[0] = one_step(datasets[number], table, failures, labels)
            for h, counts in scores.items():
                if h:
                    for i in range(1, 11):
                        counts.setdefault(f"first_{i}", 0)
                    counts.setdefault("first_none", 0)
                measurements.append(dict(**labels, horizon=h, **counts, **rates(counts, h)))
                totals[split, name, s, h].update(counts)
    for stem, multi in (("one_step", False), ("rollouts", True)):
        pooled, summary = [], []
        groups = defaultdict(list)
        for (split, name, s, h), counts in totals.items():
            if bool(h) != multi:
                continue
            metrics = rates(counts, h)
            pooled.append(dict(split=split, model=name, seed=s, horizon=h, **counts, **metrics))
            groups[split, name, h].append(metrics)
        for (split, name, h), batch in groups.items():
            record = dict(split=split, model=name, horizon=h)
            for key in batch[0]:
                values = [m[key] for m in batch if m[key] is not None]
                record[key] = mean(values) if values else None
                record[key + "_sd"] = stdev(values) if len(values) > 1 else None
            summary.append(record)
        write(directory / f"{stem}_layouts.csv", [r for r in measurements if bool(r["horizon"]) == multi])
        write(directory / f"{stem}_seeds.csv", pooled)
        write(directory / f"{stem}_summary.csv", summary)
    write(directory / "failures.csv", failures)
