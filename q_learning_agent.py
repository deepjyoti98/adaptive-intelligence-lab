"""Tabular Q-learning for discrete GridWorld states and actions."""

from random import Random

from gridworld import Action, Position, StepResult


class QLearningAgent:
    actions = tuple(Action)

    def __init__(
        self, seed: int | None = None, *, learning_rate: float = 0.1,
        discount_factor: float = 0.95, epsilon: float = 1.0,
        min_epsilon: float = 0.05, epsilon_decay: float = 0.995,
    ) -> None:
        for name, value in (
            ("learning_rate", learning_rate), ("discount_factor", discount_factor),
            ("epsilon", epsilon), ("min_epsilon", min_epsilon), ("epsilon_decay", epsilon_decay),
        ):
            if type(value) not in (int, float):
                raise TypeError(f"{name} must be numeric")
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if learning_rate == 0 or min_epsilon > epsilon:
            raise ValueError("Require positive learning_rate and min_epsilon <= epsilon")
        self.seed = seed
        self.initial_epsilon = epsilon
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay
        self._rng = Random(seed)
        self.q_table: dict[tuple[Position, Action], float] = {}

    def q_value(self, position: Position, action: Action) -> float:
        return self.q_table.get((position, action), 0.0)

    def best_actions(self, position: Position) -> list[Action]:
        values = [self.q_value(position, action) for action in self.actions]
        best = max(values)
        return [action for action, value in zip(self.actions, values) if value == best]

    def select_action(self, position: Position) -> Action:
        if self._rng.random() < self.epsilon:
            return self._rng.choice(self.actions)
        return self._rng.choice(self.best_actions(position))

    def update(self, position: Position, action: Action, result: StepResult) -> None:
        """Bootstrap through time limits. Only the goal ends future reward."""
        target = result.reward
        if not result.terminated:
            target += self.discount_factor * max(
                self.q_value(result.position, candidate) for candidate in self.actions
            )
        old = self.q_value(position, action)
        self.q_table[position, action] = old + self.learning_rate * (target - old)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)


class GreedyPolicy:
    """Read the learner's values with a separate stream for ties."""

    def __init__(self, learner: QLearningAgent, seed: int) -> None:
        self._learner = learner
        self._rng = Random(seed)

    def select_action(self, position: Position) -> Action:
        return self._rng.choice(self._learner.best_actions(position))
