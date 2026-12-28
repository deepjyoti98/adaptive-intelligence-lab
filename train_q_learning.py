"""Train tabular Q-learning and compare greedy and random policies."""

import argparse
from dataclasses import dataclass
from statistics import mean

from checkpoint import save_checkpoint
from episode_runner import EpisodeResult, run_episode
from evaluate_random import report
from gridworld import Action, GridWorld
from q_learning_agent import GreedyPolicy, QLearningAgent
from random_agent import RandomAgent


@dataclass(frozen=True)
class TrainingEpisode:
    outcome: EpisodeResult
    epsilon: float


def train(world: GridWorld, agent: QLearningAgent, episodes: int = 1000) -> list[TrainingEpisode]:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    history = []
    for _ in range(episodes):
        outcome = run_episode(world, agent, on_step=agent.update)
        history.append(TrainingEpisode(outcome, agent.epsilon))
        agent.decay_epsilon()
    return history


def policy_grid(world: GridWorld, agent: QLearningAgent) -> str:
    """Show one greedy action per cell on the starting layout."""
    world.reset()
    arrows = {Action.UP: "^", Action.DOWN: "v", Action.LEFT: "<", Action.RIGHT: ">"}
    lines = []
    for row, line in enumerate(world.render().splitlines()):
        cells = []
        for column, cell in enumerate(line):
            if cell == "#" or cell == "G" or (cell == "A" and world.terminated):
                cells.append("#" if cell == "#" else "G")
            else:
                cells.append(arrows[agent.best_actions((row, column))[0]])
        lines.append(" ".join(cells))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1000, help="training episode count")
    parser.add_argument("--render", action="store_true", help="render first greedy evaluation episode")
    parser.add_argument("--save-checkpoint", metavar="PATH")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    world = GridWorld()
    agent = QLearningAgent(args.seed)
    history = train(world, agent, args.episodes)
    if args.save_checkpoint:
        save_checkpoint(args.save_checkpoint, world, agent, len(history))
    print(f"Training seed {args.seed}")
    for start in range(0, len(history), 100):
        batch = history[start:start + 100]
        print(f"Episodes {start + 1}-{start + len(batch)}  "
              f"success {mean(r.outcome.terminated for r in batch):.1%}  "
              f"mean reward {mean(r.outcome.total_reward for r in batch):.3f}  "
              f"mean steps {mean(r.outcome.steps for r in batch):.3f}  "
              f"epsilon {batch[0].epsilon:.4f} to {batch[-1].epsilon:.4f}")
    print("Greedy policy", policy_grid(world, agent), sep="\n")
    greedy = GreedyPolicy(agent, args.seed + 1)
    baseline = RandomAgent(args.seed)
    print("Greedy evaluation")
    print(report([run_episode(world, greedy, render=args.render and i == 0) for i in range(1000)]))
    print("Random baseline")
    print(report([run_episode(world, baseline) for _ in range(1000)]))


if __name__ == "__main__":
    main()
