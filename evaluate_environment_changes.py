"""Compare frozen and random policies across six fixed layouts."""

import argparse
from collections import deque

from checkpoint import load_checkpoint
from episode_runner import Agent, EpisodeResult, run_episode
from evaluate_random import report
from gridworld import Action, GridWorld
from q_learning_agent import GreedyPolicy
from random_agent import RandomAgent


SCENARIOS = {
    "control": {},
    "block-right": {"obstacles": [(0, 1)]},
    "block-down": {"obstacles": [(1, 0)]},
    "large": {"rows": 7, "columns": 7},
    "large-far": {"rows": 7, "columns": 7, "goal": (6, 6)},
    "top-right": {"goal": (0, 4)},
}


def shortest_path_length(world: GridWorld) -> int | None:
    """Return the minimum move count ignoring the time limit, or None if unreachable."""
    config = world.configuration()
    blocked = set(config["obstacles"])
    queue = deque([(config["start"], 0)])
    seen = {config["start"]}
    while queue:
        position, distance = queue.popleft()
        if position == config["goal"]:
            return distance
        for action in Action:
            dr, dc = action.value
            row, column = position[0] + dr, position[1] + dc
            neighbor = (row, column)
            if not (0 <= row < config["rows"] and 0 <= column < config["columns"]):
                continue
            if neighbor not in seen and neighbor not in blocked:
                seen.add(neighbor)
                queue.append((neighbor, distance + 1))
    return None


def scenarios(original: GridWorld) -> dict[str, GridWorld]:
    config = original.configuration()
    if (config["rows"], config["columns"], config["goal"]) != (5, 5, (4, 4)) or config["obstacles"]:
        raise ValueError("Expected an obstacle-free 5x5 checkpoint with goal (4, 4)")
    return {name: GridWorld(**(config | changes)) for name, changes in SCENARIOS.items()}


def evaluate(world: GridWorld, policy: Agent, episodes: int = 1000,
             render: bool = False) -> list[EpisodeResult]:
    return [run_episode(world, policy, render=render and i == 0) for i in range(episodes)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=0, help="random seed, greedy uses seed + 1")
    parser.add_argument("--render", choices=SCENARIOS, help="show the first greedy episode")
    args = parser.parse_args()
    try:
        saved = load_checkpoint(args.checkpoint)
        worlds = scenarios(saved.world)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Training seed {saved.agent.seed}, greedy seed {args.seed + 1}, random seed {args.seed}")
    for name, world in worlds.items():
        distance = shortest_path_length(world)
        if distance is None or distance > world.configuration()["max_steps"]:
            parser.error(f"{name} goal unreachable within the step limit")
        print(f"\n{name} shortest path {distance}")
        greedy = GreedyPolicy(saved.agent, args.seed + 1)
        print("Greedy", report(evaluate(world, greedy, render=args.render == name)), sep="\n")
        print("Random", report(evaluate(world, RandomAgent(args.seed))), sep="\n")


if __name__ == "__main__":
    main()
