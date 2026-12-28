"""Run a GridWorld episode and record its outcome."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from gridworld import Action, GridWorld, Position, StepResult


class Agent(Protocol):
    def select_action(self, position: Position) -> Action: ...


@dataclass(frozen=True)
class EpisodeResult:
    total_reward: float
    steps: int
    terminated: bool
    truncated: bool


def run_episode(
    world: GridWorld, agent: Agent, *, render: bool = False,
    on_step: Callable[[Position, Action, StepResult], None] | None = None,
) -> EpisodeResult:
    """Reset the world and run until it reaches either ending condition."""
    world.reset()
    total_reward = 0.0
    if render:
        print("Start", world.render(), sep="\n")
    while not (world.terminated or world.truncated):
        position = world.position
        action = agent.select_action(position)
        result = world.step(action)
        if on_step is not None:
            on_step(position, action, result)
        total_reward += result.reward
        if render:
            print(f"Step {world.step_count} {action.name} ({result.reward:+g})")
            print(world.render())
    return EpisodeResult(total_reward, world.step_count, world.terminated, world.truncated)
