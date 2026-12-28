"""Fit the seed-0 Q-table by supervised regression and compare greedy policies."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import mse_loss

from checkpoint import Checkpoint, load_checkpoint
from episode_runner import run_episode
from evaluate_environment_changes import shortest_path_length
from evaluate_random import report
from neural_q_network import ACTIONS, NeuralAgent, NeuralQNetwork
from q_learning_agent import GreedyPolicy
from train_q_learning import policy_grid

SOURCE = Path("checkpoints/milestone5-seed0.json")
WEIGHTS = Path("checkpoints/neural-seed0.pt")


def targets(saved: Checkpoint) -> tuple[list, list, list]:
    """Return eligible positions, observed regression targets and missing keys."""
    config = saved.world.configuration()
    positions, observed, missing = [], [], []
    for row in range(config["rows"]):
        for column in range(config["columns"]):
            position = (row, column)
            if position == config["goal"] or position in config["obstacles"]:
                continue
            positions.append(position)
            for index, action in enumerate(ACTIONS):
                key = position, action
                if key in saved.agent.q_table:
                    observed.append((position, index, saved.agent.q_table[key]))
                else:
                    missing.append((position, action.name))
    return positions, observed, missing


def fit(model: NeuralQNetwork, observed: list, epochs: int = 5000) -> tuple[float, float]:
    """Optimize one scalar output per observed state-action pair."""
    if not observed:
        raise ValueError("No observed Q-values")
    inputs = torch.stack([model.encode(p) for p, _, _ in observed])
    indices = torch.tensor([i for _, i, _ in observed])
    labels = torch.tensor([q for _, _, q in observed], dtype=torch.float32)
    rows = torch.arange(len(observed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    for epoch in range(epochs):
        loss = mse_loss(model(inputs)[rows, indices], labels)
        if epoch == 0:
            initial = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final = mse_loss(model(inputs)[rows, indices], labels).item()
    return initial, final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", action="store_true", help="evaluate saved weights without fitting")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    saved = load_checkpoint(SOURCE)
    config = saved.world.configuration()
    positions, observed, missing = targets(saved)
    print(f"Observed {len(observed)}, missing {len(missing)}", missing)
    if args.load:
        model = NeuralQNetwork.load(WEIGHTS)
    else:
        model = NeuralQNetwork(config["rows"], config["columns"])
        initial, final = fit(model, observed)
        print(f"MSE {initial:.9g} -> {final:.9g}")
        model.save(WEIGHTS)
    if (model.rows, model.columns) != (config["rows"], config["columns"]):
        parser.error("Model dimensions differ from the source grid")
    print("Parameters", sum(p.numel() for p in model.parameters()))
    neural = NeuralAgent(model, seed=1)
    with torch.inference_mode():
        errors = [abs(model(model.encode(p))[i].item() - q) for p, i, q in observed]
    print(f"MAE {sum(errors)/len(errors):.9g}, max error {max(errors):.9g}")
    complete = [p for p in positions if all((p, a) in saved.agent.q_table for a in ACTIONS)]
    matches = sum(neural.best_actions(p) == saved.agent.best_actions(p) for p in complete)
    print(f"Greedy set agreement {matches}/{len(complete)} complete positions")
    shortest = shortest_path_length(saved.world)
    for name, values, policy in [("Table", saved.agent, GreedyPolicy(saved.agent, 1)),
                                 ("Neural", neural, neural)]:
        print(name, policy_grid(saved.world, values), sep="\n")
        results = [run_episode(saved.world, policy) for _ in range(1000)]
        print(report(results))
        optimal = sum(r.terminated and r.steps == shortest for r in results)
        print(f"Shortest path ({shortest} steps): {optimal}/1000")


if __name__ == "__main__":
    main()
