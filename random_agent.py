"""Uniform random policy for GridWorld."""

from random import Random

from gridworld import Action, Position


class RandomAgent:
    """Draw actions from a private random stream."""

    _actions = tuple(Action)

    def __init__(self, seed: int | None = None) -> None:
        self._rng = Random(seed)

    def select_action(self, position: Position) -> Action:
        """Choose uniformly, independent of the current position."""
        return self._rng.choice(self._actions)
