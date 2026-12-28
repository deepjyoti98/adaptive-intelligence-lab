"""Evaluate a random agent on the default GridWorld."""

import argparse
from statistics import mean

from episode_runner import EpisodeResult, run_episode
from gridworld import GridWorld
from random_agent import RandomAgent


def report(results: list[EpisodeResult]) -> str:
    """Summarize a nonempty batch of episodes."""
    successes = [r.steps for r in results if r.terminated]
    successful_mean = f"{mean(successes):.3f}" if successes else "N/A"
    return "\n".join([
        f"Episodes: {len(results)}",
        f"Success rate: {len(successes) / len(results):.1%}",
        f"Truncation rate: {mean(r.truncated for r in results):.1%}",
        f"Mean total reward: {mean(r.total_reward for r in results):.3f}",
        f"Mean episode length: {mean(r.steps for r in results):.3f}",
        f"Mean steps for successful episodes: {successful_mean}",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="agent seed (default: 0)")
    parser.add_argument("--render", action="store_true", help="run and display one episode")
    args = parser.parse_args()
    world = GridWorld()
    agent = RandomAgent(args.seed)
    episodes = 1 if args.render else 1000
    results = [run_episode(world, agent, render=args.render) for _ in range(episodes)]
    print(f"Seed: {args.seed}")
    print(report(results))


if __name__ == "__main__":
    main()
