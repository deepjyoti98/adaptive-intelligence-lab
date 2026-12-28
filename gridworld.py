"""A deterministic grid environment with zero-based (row, column) positions."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from math import isfinite

Position = tuple[int, int]


@dataclass(frozen=True)
class StepResult:
    """Outcome of one attempted action."""

    position: Position
    reward: float
    terminated: bool
    truncated: bool


def _validate_reward(value: float) -> float:
    if type(value) not in (int, float):
        raise TypeError("Rewards must be integers or floats")
    try:
        reward = float(value)
    except OverflowError as exc:
        raise ValueError("Reward exceeds the float range") from exc
    if not isfinite(reward):
        raise ValueError("Rewards must be finite")
    return reward


class Action(Enum):
    """Each action's value is its displacement in rows and columns."""

    UP = (-1, 0)
    DOWN = (1, 0)
    LEFT = (0, -1)
    RIGHT = (0, 1)


class GridWorld:
    """A fixed layout with one moving agent. The default goal is bottom right."""

    def __init__(
        self,
        rows: int = 5,
        columns: int = 5,
        start: Position = (0, 0),
        goal: Position | None = None,
        obstacles: Iterable[Position] = (),
        *,
        movement_reward: float = -1.0,
        goal_reward: float = 10.0,
        max_steps: int = 100,
    ) -> None:
        for size in (rows, columns):
            if type(size) is not int:
                raise TypeError("Grid dimensions must be integers")
            if size < 1:
                raise ValueError("Grid dimensions must be positive")
        self._rows = rows
        self._columns = columns
        self._start = self._validate_position(start)
        self._goal = self._validate_position(
            (rows - 1, columns - 1) if goal is None else goal
        )
        self._obstacles = frozenset(self._validate_position(p) for p in obstacles)
        if start in self._obstacles or self._goal in self._obstacles:
            raise ValueError("An obstacle cannot occupy the start or goal")
        if type(max_steps) is not int:
            raise TypeError("max_steps must be an integer")
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self._max_steps = max_steps
        self._movement_reward = _validate_reward(movement_reward)
        self._goal_reward = _validate_reward(goal_reward)
        self._position = self._start
        self._step_count = 0

    def configuration(self) -> dict:
        """Return the constructor settings, independent of episode state."""
        return dict(rows=self._rows, columns=self._columns, start=self._start,
                    goal=self._goal, obstacles=sorted(self._obstacles),
                    movement_reward=self._movement_reward, goal_reward=self._goal_reward,
                    max_steps=self._max_steps)

    def _in_bounds(self, position: Position) -> bool:
        row, column = position
        return 0 <= row < self._rows and 0 <= column < self._columns

    def _validate_position(self, position: Position) -> Position:
        if not isinstance(position, tuple) or len(position) != 2:
            raise TypeError("A position must be a (row, column) tuple")
        if any(type(value) is not int for value in position):
            raise TypeError("Position coordinates must be integers")
        if not self._in_bounds(position):
            raise ValueError(f"Position outside grid: {position}")
        return position

    @property
    def position(self) -> Position:
        return self._position

    @property
    def terminated(self) -> bool:
        return self._position == self._goal

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def truncated(self) -> bool:
        return self.step_count >= self._max_steps and not self.terminated

    def reset(self) -> Position:
        """Start a fresh episode at the configured position."""
        self._step_count = 0
        self._position = self._start
        return self.position

    def step(self, action: Action) -> StepResult:
        """Attempt one move. Raise RuntimeError if the episode has ended."""
        if self.terminated or self.truncated:
            raise RuntimeError("Episode has ended; call reset() before stepping")
        if not isinstance(action, Action):
            raise TypeError("Expected an Action")
        row, column = self.position
        dr, dc = action.value
        candidate = (row + dr, column + dc)
        if self._in_bounds(candidate) and candidate not in self._obstacles:
            self._position = candidate
        self._step_count += 1
        reward = self._goal_reward if self.terminated else self._movement_reward
        return StepResult(self.position, reward, self.terminated, self.truncated)

    def render(self) -> str:
        """Return ASCII rows with A for agent, G for goal, # for obstacle and . for floor."""
        cells = [["."] * self._columns for _ in range(self._rows)]
        for row, column in self._obstacles:
            cells[row][column] = "#"
        row, column = self._goal
        cells[row][column] = "G"
        row, column = self.position
        cells[row][column] = "A"
        return "\n".join("".join(row_cells) for row_cells in cells)


if __name__ == "__main__":
    print(GridWorld().render())
