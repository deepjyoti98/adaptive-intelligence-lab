"""Session-local prediction updates from executed actions only."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from random import Random

import torch

from gridworld import GridWorld
from model_based_planner import Planner
from train_world_model import loss
from world_model import ACTIONS, CELLS, WorldModel, encode, index

METHODS = ("frozen", "memory", "neural")


@dataclass(frozen=True)
class Config:
    lr: float = 0.0003
    capacity: int = 512
    batch: int = 32
    device: str = "cpu"


class Session:
    def __init__(self, source: WorldModel, method, goal, blocks, seed, config=Config()):
        if method not in METHODS or min(config.capacity, config.batch, config.lr) <= 0:
            raise ValueError("Invalid adaptation configuration")
        self.method = method
        self.config = config
        self.goal = goal
        self.world = GridWorld(goal=goal, obstacles=blocks)
        self.model = deepcopy(source).to(config.device).eval()
        self.optimizer = (torch.optim.Adam(self.model.parameters(), lr=config.lr)
                          if method == "neural" else None)
        self.rng = Random(f"replay-{seed}")
        self.replay = deque(maxlen=config.capacity)
        self.memory = {}
        self.seen = set()
        self.keys = [(goal, pos, a) for pos in CELLS for a in ACTIONS]
        self.indices = {key: i for i, key in enumerate(self.keys)}
        self.inputs = torch.tensor([encode(p, goal, a, blocks, "map") for _, p, a in self.keys],
                                   device=config.device)
        self.table = {}
        self.refresh()
        self.original = self.table.copy()
        self.planner = Planner(self.table, goal, 5, seed, discount=0.95)
        self.updates = 0
        self.history = []
        self.episode = 1

    @torch.inference_mode()
    def refresh(self):
        positions, ends = self.model(self.inputs)
        self.table.update(zip(self.keys, zip(map(CELLS.__getitem__, positions.argmax(1).tolist()),
                                             (ends >= 0).tolist())))

    def learn(self, key, result):
        """Sample prior observations before appending the mandatory newest example."""
        latest = self.indices[key], index(result.position), float(result.terminated)
        count = min(self.config.batch - 1, len(self.replay), self.config.capacity - 1)
        batch = [latest, *self.rng.sample(self.replay, count)]
        self.replay.append(latest)
        indices, positions, terminals = zip(*batch)
        device = self.config.device
        self.model.train()
        error = loss(self.model, self.inputs[list(indices)], torch.tensor(positions, device=device),
                     torch.tensor(terminals, device=device))
        self.optimizer.zero_grad()
        error.backward()
        self.optimizer.step()
        self.updates += 1
        self.model.eval()
        self.refresh()
        return error.item()

    def advance(self, budget):
        while len(self.history) < budget:
            position = self.world.position
            action = self.planner.select_action(position)
            key = self.goal, position, action
            before = self.table[key]
            result = self.world.step(action)
            self.seen.add(key)
            error = None
            if self.method == "memory":
                self.memory[key] = (result.position, result.reward, result.terminated)
                self.table[key] = result.position, result.terminated
            elif self.method == "neural":
                error = self.learn(key, result)
            if self.method != "frozen":
                self.planner.cache.clear()
            self.history.append(dict(interaction=len(self.history) + 1, episode=self.episode,
                                     position=position, action=action.name, original=self.original[key],
                                     before=before, actual=result.position, reward=result.reward,
                                     terminated=result.terminated, truncated=result.truncated,
                                     after=self.table[key], blocked=result.position == position,
                                     updates=self.updates, loss=error, replay=len(self.replay),
                                     stored=len(self.memory), distinct=len(self.seen)))
            if result.terminated or result.truncated:
                self.episode += 1
                self.world.reset()
