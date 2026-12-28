"""One-step DQN with uniform replay and periodic hard target updates."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from random import Random

import torch
from torch import nn

from evaluate_adaptation import interaction_epsilon
from gridworld import Action, GridWorld, Position, StepResult
from neural_q_network import ACTIONS, NeuralQNetwork, observation


@dataclass(frozen=True)
class DQNConfig:
    learning_rate: float = 0.001
    discount: float = 0.95
    capacity: int = 5000
    batch_size: int = 32
    warmup: int = 128
    frequency: int = 4
    sync_interval: int = 100

    def __post_init__(self) -> None:
        counts = (self.capacity, self.batch_size, self.warmup, self.frequency, self.sync_interval)
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError("DQN counts must be positive integers")
        if self.batch_size > self.capacity or not 0 <= self.discount <= 1:
            raise ValueError("Invalid batch size or discount")
        if not 0 < self.learning_rate < float("inf"):
            raise ValueError("Invalid learning rate")


@dataclass(frozen=True)
class Transition:
    position: Position
    action: Action
    result: StepResult  # next position, reward and both ending flags
    state: tuple[float, ...] = ()
    next_state: tuple[float, ...] = ()


class DQNAgent:
    def __init__(self, seed: int, device: str = "cpu", config: DQNConfig = DQNConfig(),
                 *, encoder: str = "position", decay_steps: int = 6000):
        self.config = config
        self.decay_steps = decay_steps
        self.device = torch.device(device)
        self.actions_rng = Random(seed)
        self.replay_rng = Random(f"replay-{seed}")
        self.replay: deque[Transition] = deque(maxlen=config.capacity)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.online = NeuralQNetwork(5, 5, encoder).to(self.device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.loss_fn = nn.HuberLoss()
        self.interactions = 0
        self.updates = 0
        self.last_loss = None
        self.bind(GridWorld())

    def bind(self, world: GridWorld) -> None:
        """Prepare immutable observations for the next fixed-layout episode."""
        self.states = {(r, c): observation(world, (r, c), self.online.encoder)
                       for r in range(5) for c in range(5)}
        self.inputs = {p: torch.tensor(x, device=self.device) for p, x in self.states.items()}

    @property
    def epsilon(self) -> float:
        return interaction_epsilon(self.interactions, self.decay_steps)

    @torch.no_grad()
    def select_action(self, position: Position) -> Action:
        if self.actions_rng.random() < self.epsilon:
            return self.actions_rng.choice(ACTIONS)
        values = self.online(self.inputs[position]).tolist()
        best = max(values)
        return self.actions_rng.choice([a for a, v in zip(ACTIONS, values) if v == best])

    def sample(self) -> list[Transition]:
        return self.replay_rng.sample(self.replay, self.config.batch_size)

    @torch.no_grad()
    def targets(self, batch: list[Transition]) -> torch.Tensor:
        """Only goal termination suppresses bootstrapping."""
        next_inputs = torch.tensor([t.next_state or self.states[t.result.position] for t in batch],
                                   device=self.device)
        future = self.target(next_inputs).amax(dim=1)
        rewards = torch.tensor([t.result.reward for t in batch], device=self.device)
        terminal = torch.tensor([t.result.terminated for t in batch], device=self.device)
        return rewards + self.config.discount * future.masked_fill(terminal, 0)

    def update(self, position: Position, action: Action, result: StepResult) -> None:
        self.replay.append(Transition(position, action, result, self.states[position],
                                      self.states[result.position]))
        self.interactions += 1
        cfg = self.config
        if self.interactions < cfg.warmup or len(self.replay) < cfg.batch_size:
            return
        if self.interactions % cfg.frequency:
            return
        batch = self.sample()
        inputs = torch.tensor([t.state for t in batch], device=self.device)
        actions = torch.tensor([ACTIONS.index(t.action) for t in batch], device=self.device)
        predictions = self.online(inputs).gather(1, actions[:, None]).squeeze(1)
        loss = self.loss_fn(predictions, self.targets(batch))
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.last_loss = loss.item()
        self.updates += 1
        if self.updates % cfg.sync_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
