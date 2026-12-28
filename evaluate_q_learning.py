"""Evaluate a saved Q-table in its original environment."""

import argparse

from checkpoint import Checkpoint, load_checkpoint
from episode_runner import EpisodeResult, run_episode
from evaluate_random import report
from q_learning_agent import GreedyPolicy
from train_q_learning import policy_grid


def evaluate(saved: Checkpoint, seed: int, episodes: int = 1000,
             render: bool = False) -> list[EpisodeResult]:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    policy = GreedyPolicy(saved.agent, seed)
    return [run_episode(saved.world, policy, render=render and i == 0) for i in range(episodes)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, help="evaluation tie-breaking seed")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--render", action="store_true", help="show the first episode")
    args = parser.parse_args()
    try:
        saved = load_checkpoint(args.checkpoint)
        seed = args.seed
        if seed is None:
            seed = saved.agent.seed + 1 if saved.agent.seed is not None else 0
        print(f"Training episodes {saved.training_episodes}, evaluation seed {seed}")
        print(policy_grid(saved.world, saved.agent))
        print(report(evaluate(saved, seed, args.episodes, args.render)))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
