"""Replay and source anchoring for the dynamic world-model experiment."""

import torch

from dynamic_session import DynamicSession
from train_world_model import loss
from world_model import ACTIONS, index

NEURAL = ("uniform", "balanced", "anchor", "combined", "static")
FIELDS = ("prediction_loss", "penalty", "weighted", "total", "batch_A", "batch_B",
          "short_A", "short_B", "fallback_A", "fallback_B")


def sample_batch(latest, replay, size, balanced, rng):
    """Entries begin with the context name. Sample distinct earlier indices."""
    size = min(size, len(replay) + 1)
    active = latest[0]
    other = "B" if active == "A" else "A"
    shortage = {"A": 0, "B": 0}
    if balanced and any(r[0] != active for r in replay):
        # Assign the odd slot to the latest context, counting the mandatory entry.
        pools = {"A": [], "B": []}
        for i, r in enumerate(replay):
            pools[r[0]].append(i)
        target = {active: size - size // 2 - 1, other: size // 2}
        for name in pools:
            shortage[name] = max(0, target[name] - len(pools[name]))
        selected = []
        for name, opposite in (("A", "B"), ("B", "A")):
            count = target[name] - shortage[name] + shortage[opposite]
            selected.extend(replay[i] for i in rng.sample(pools[name], count))
    else:
        selected = rng.sample(replay, size - 1)
    batch = [latest, *selected]
    a = sum(row[0] == "A" for row in batch)
    return batch, (a, size - a, shortage["A"], shortage["B"], shortage["B"], shortage["A"])


def penalty(model, reference):
    return sum((p - prior).square().sum() for p, prior in zip(model.parameters(), reference))


class ContinualSession(DynamicSession):
    def __init__(self, world, goal, strategy, seed, source, config, strength):
        if strategy not in NEURAL:
            raise ValueError(strategy)
        super().__init__(world, goal, "neural", seed, source, config)
        self.reference = tuple(p.detach().clone() for p in self.model.parameters())
        self.balanced = strategy in ("balanced", "combined")
        self.strength = strength if strategy in ("anchor", "combined") else 0
        self.curve = []

    @torch.no_grad()
    def displacement(self):
        return penalty(self.model, self.reference).sqrt().item()

    def learn(self, position, action, result):
        row = index(position) * len(ACTIONS) + ACTIONS.index(action)
        latest = (self.world.active, self.x[row].clone(), index(result.position),
                  float(result.terminated))
        batch, counts = sample_batch(latest, self.replay, min(self.config.batch, self.config.capacity),
                                     self.balanced, self.rng)
        self.replay.append(latest)
        _, x, y, z = zip(*batch)
        self.model.train()
        device = self.config.device
        prediction = loss(self.model, torch.stack(x), torch.tensor(y, device=device),
                          torch.tensor(z, device=device))
        with torch.set_grad_enabled(bool(self.strength)):
            distance = penalty(self.model, self.reference)
            weighted = self.strength * distance
        total = prediction + weighted if self.strength else prediction
        self.optimizer.zero_grad()
        total.backward()
        self.optimizer.step()
        self.updates += 1
        self.model.eval()
        self.refresh()
        self.curve.append((prediction.item(), distance.item(), weighted.item(), total.item(), *counts))
        return total.item()
