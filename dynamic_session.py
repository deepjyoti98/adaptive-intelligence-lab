"""Online prediction and planning using only the currently visible context."""

from collections import deque
from copy import deepcopy
from random import Random

import torch

from evaluate_planning import exact_table
from model_based_planner import Planner
from online_world_model import Config, METHODS
from train_world_model import loss
from world_model import ACTIONS, CELLS, encode, index


def inputs(goal, blocks, device):
    return torch.tensor([encode(s, goal, a, blocks, "map") for s in CELLS for a in ACTIONS],
                        device=device)


@torch.inference_mode()
def predict(model, goal, blocks, features, memory):
    pos, end = model(features)
    positions, flags = pos.argmax(1).tolist(), (end >= 0).tolist()
    table = {}
    for i, (s, a) in enumerate((s, a) for s in CELLS for a in ACTIONS):
        key = goal, s, a
        stored = memory.get((blocks, *key))
        table[key] = (stored[0], stored[2]) if stored else (CELLS[positions[i]], flags[i])
    return table


class DynamicSession:
    def __init__(self, world, goal, method, seed, source=None, config=Config()):
        if method not in (*METHODS, "exact"):
            raise ValueError(method)
        self.world, self.goal, self.method = world, goal, method
        self.config = config
        self.model = None if method == "exact" else deepcopy(source).to(config.device).eval()
        self.optimizer = (torch.optim.Adam(self.model.parameters(), lr=config.lr)
                          if method == "neural" else None)
        self.replay = deque(maxlen=config.capacity)
        self.rng = Random(f"replay-{seed}")
        self.memory, self.seen = {}, set()
        self.history = []
        self.updates = 0
        self.episode = 1
        self.planner = Planner({}, goal, 5, seed, discount=0.95)
        self.prepare()

    def snapshot(self, blocks):
        if self.method == "exact":
            return {k: v for k, v in exact_table(blocks).items() if k[0] == self.goal}
        x = inputs(self.goal, blocks, self.config.device)
        return predict(self.model, self.goal, blocks, x, self.memory)

    def refresh(self):
        self.planner.table = (self.snapshot(self.blocks) if self.method == "exact" else
                              predict(self.model, self.goal, self.blocks, self.x, self.memory))
        self.planner.cache.clear()

    def prepare(self):
        self.world.prepare()
        blocks = self.world.maps[self.world.active]
        if getattr(self, "blocks", None) != blocks:
            self.blocks = blocks
            if self.model is not None:
                self.x = inputs(self.goal, blocks, self.config.device)
            self.refresh()

    def learn(self, position, action, result):
        # Store the encoded input itself. Subsequent switches replace self.x.
        row = index(position) * len(ACTIONS) + ACTIONS.index(action)
        latest = self.x[row].clone(), index(result.position), float(result.terminated)
        n = min(len(self.replay), self.config.batch - 1, self.config.capacity - 1)
        x, y, z = zip(latest, *self.rng.sample(self.replay, n))
        self.replay.append(latest)
        self.model.train()
        error = loss(self.model, torch.stack(x), torch.tensor(y, device=self.config.device),
                     torch.tensor(z, device=self.config.device))
        self.optimizer.zero_grad()
        error.backward()
        self.optimizer.step()
        self.updates += 1
        self.model.eval()
        self.refresh()
        return error.item()

    def advance(self, budget):
        w = self.world
        while w.completed < budget:
            self.prepare()
            pos = w.position
            action = self.planner.select_action(pos)
            key = self.goal, pos, action
            context = self.blocks, *key
            before = self.planner.table[key]
            hit = context in self.memory
            result = w.step(action)
            self.seen.add(context)
            error = None
            if self.method == "memory":
                self.memory[context] = result.position, result.reward, result.terminated
                self.planner.table[key] = result.position, result.terminated
                self.planner.cache.clear()
            elif self.method == "neural":
                error = self.learn(pos, action, result)
            actual = result.position, result.terminated
            after = self.planner.table[key]
            self.history.append(dict(t=w.completed - 1, phase=w.phase, requested=w.requested,
                active=w.active, realized=w.realized, episode=self.episode, step=w.step_count,
                position=pos, action=action.name, before=before, actual=result.position,
                terminated=result.terminated, truncated=result.truncated, reward=result.reward,
                blocked=pos == result.position, hit=hit, wrong=before != actual, after=after,
                corrected=before != actual and after == actual, loss=error, updates=self.updates,
                replay=len(self.replay), stored=len(self.memory), distinct=len(self.seen)))
            if result.terminated or result.truncated:
                w.reset()
                self.episode += 1
