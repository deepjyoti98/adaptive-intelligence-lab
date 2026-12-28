"""Generate layout-disjoint simulator data and fit action-conditioned predictors."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from evaluate_environment_changes import shortest_path_length
from evaluate_neural_transfer import TARGETS, write_csv as write
from evaluate_world_model import evaluate_all
from gridworld import Action, GridWorld
from world_model import ACTIONS, CELLS, GOALS, WIDTH, WorldModel, encode, index

SPLITS = ("train", "validation", "test")


def layouts(seed=9100, sizes=(32, 8, 8)):
    """Sample distinct maps before collecting any labels."""
    rng = Random(seed)
    cells = [p for p in CELLS if p not in GOALS and p != (0, 0)]
    # Earlier layouts have at most one obstacle except the transfer wall.
    used = {tuple(sorted(config.get("obstacles", []))) for config in TARGETS.values()}
    result = []
    for split, count in zip(SPLITS, sizes):
        for _ in range(count):
            size = 2 + len(result) % 5
            for attempt in range(10000):
                blocks = tuple(sorted(rng.sample(cells, size)))
                if blocks in used:
                    continue
                if all(shortest_path_length(GridWorld(goal=g, obstacles=blocks)) is not None
                       for g in GOALS):
                    used.add(blocks)
                    result.append((split, len(result), blocks))
                    break
            else:
                raise ValueError("Could not sample enough reachable layouts")
    return result


def transitions(layout):
    split, number, blocks = layout
    for goal in GOALS:
        for position in CELLS:
            if position == goal or position in blocks:
                continue
            for action in ACTIONS:
                result = GridWorld(start=position, goal=goal, obstacles=blocks).step(action)
                yield dict(split=split, layout=number, obstacles=blocks, goal=goal, position=position,
                           action=action.name, next_position=result.position,
                           reward=result.reward, terminated=result.terminated)


def tensors(rows, representation, device):
    features = [encode(r["position"], r["goal"], Action[r["action"]], r["obstacles"], representation)
                for r in rows]
    return (torch.tensor(features, device=device),
            torch.tensor([index(r["next_position"]) for r in rows], device=device),
            torch.tensor([float(r["terminated"]) for r in rows], device=device))


def loss(model, inputs, positions, terminated):
    logits, end = model(inputs)
    return F.cross_entropy(logits, positions) + F.binary_cross_entropy_with_logits(end, terminated)


def fit(model, train, validation, seed, epochs, batch_size, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    history = []
    best_loss = float("inf")
    count = len(train[0])
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        order = torch.randperm(count, generator=generator).to(train[0].device)
        for indices in order.split(batch_size):
            error = loss(model, *(x[indices] for x in train))
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
            total += error.item() * len(indices)
        model.eval()
        with torch.no_grad():
            score = loss(model, *validation).item()
        history.append(dict(model=model.representation, seed=seed, epoch=epoch,
                            train_loss=total / count, validation_loss=score))
        if score < best_loss:
            best_loss = score
            best_epoch = epoch
            weights = deepcopy(model.state_dict())
    model.load_state_dict(weights)
    return history, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs=3, type=int, default=[32, 8, 8])
    parser.add_argument("--dataset-seed", type=int, default=9100)
    parser.add_argument("--rollout-seed", type=int, default=9101)
    parser.add_argument("--sequences", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(*args.sizes, args.hidden, args.epochs, args.batch_size, args.sequences, args.lr) <= 0:
        parser.error("Sizes, epochs and learning rate must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct training seeds")
    torch.set_num_threads(1)
    start = perf_counter()
    root, weights = Path("results/world_model"), Path("checkpoints/world_model")
    run = 1
    while (root / str(run)).exists() or (weights / str(run)).exists():
        run += 1
    directory = root / str(run)
    directory.mkdir(parents=True)
    (directory / "settings.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    maps = layouts(args.dataset_seed, args.sizes)
    rows = [row for layout in maps for row in transitions(layout)]
    write(directory / "transitions.csv", rows)
    print(directory, len(rows), "transitions", flush=True)
    curves, paths = [], []
    for representation in WIDTH:
        train, validation = [tensors([r for r in rows if r["split"] == split], representation,
                                     args.device) for split in SPLITS[:2]]
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = WorldModel(representation, args.hidden).to(args.device)
            history, epoch = fit(model, train, validation, seed, args.epochs, args.batch_size, args.lr)
            curves.extend(history)
            path = weights / str(run) / f"{representation}-{seed}.pt"
            model.cpu().save(path, seed, epoch)
            paths.append((representation, seed, path))
            print(path, "epoch", epoch, path.stat().st_size, "bytes", flush=True)
    write(directory / "curves.csv", curves)
    print("Seconds through training", perf_counter() - start, flush=True)
    evaluate_all(directory, maps, rows, paths, args.rollout_seed, args.sequences)
    print("Total seconds", perf_counter() - start)


if __name__ == "__main__":
    main()
