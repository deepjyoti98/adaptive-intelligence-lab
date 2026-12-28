"""Receding-horizon search over a fixed predictor's transition table."""

from dataclasses import dataclass
from random import Random

from gridworld import Action, Position
from world_model import ACTIONS, predicted_reward


@dataclass(frozen=True)
class Plan:
    actions: tuple[Action, ...]
    positions: tuple[Position, ...]
    value: float
    terminated: bool


class Planner:
    """Memoize optimal continuations. Randomize only the executed first action."""

    def __init__(self, table, goal: Position, horizon: int, seed: int, discount=0.95):
        if horizon < 1:
            raise ValueError("Planning horizon must be positive")
        self.table = table
        self.goal = goal
        self.horizon = horizon
        self.discount = discount
        self.rng = Random(seed)
        self.cache = {}
        self.queries = 0
        self.last_plan = None

    def rank(self, plan: Plan) -> tuple[float, int]:
        row, col = plan.positions[-1]
        distance = abs(row - self.goal[0]) + abs(col - self.goal[1])
        return plan.value, -distance

    def best(self, position: Position, remaining: int) -> list[Plan]:
        key = position, remaining
        if key in self.cache:
            return self.cache[key]
        candidates = []
        for action in ACTIONS:
            dest, end = self.table[self.goal, position, action]
            self.queries += 1
            reward = predicted_reward(end)
            if end or remaining == 1:
                plan = Plan((action,), (dest,), reward, end)
            else:
                tail = self.best(dest, remaining - 1)[0]
                plan = Plan((action,) + tail.actions, (dest,) + tail.positions,
                            reward + self.discount * tail.value, tail.terminated)
            candidates.append(plan)
        top = max(map(self.rank, candidates))
        self.cache[key] = [p for p in candidates if self.rank(p) == top]
        return self.cache[key]

    def select_action(self, position: Position) -> Action:
        self.last_plan = self.rng.choice(self.best(position, self.horizon))
        return self.last_plan.actions[0]
