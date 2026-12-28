"""One-step supervised dynamics for a static 5x5 GridWorld."""

from pathlib import Path

import torch
from torch import nn

from gridworld import Action, Position

ACTIONS = tuple(Action)
GOALS = ((4, 4), (0, 4), (4, 0))
CELLS = tuple(divmod(i, 5) for i in range(25))
WIDTH = {"basic": 54, "map": 79}


def index(position: Position) -> int:
    return 5 * position[0] + position[1]


def encode(position, goal, action, obstacles, representation):
    features = [0.] * WIDTH[representation]
    features[index(position)] = 1.
    features[25 + index(goal)] = 1.
    features[50 + ACTIONS.index(action)] = 1.
    if representation == "map":
        for cell in obstacles:
            features[54 + index(cell)] = 1.
    return features


def predicted_reward(terminated: bool) -> float:
    """The known simulator reward convention, independent of the position head."""
    return 10.0 if terminated else -1.0


class WorldModel(nn.Module):
    def __init__(self, representation: str, hidden: int = 64):
        super().__init__()
        self.representation = representation
        self.hidden = hidden
        self.features = nn.Sequential(nn.Linear(WIDTH[representation], hidden), nn.ReLU(),
                                      nn.Linear(hidden, hidden), nn.ReLU())
        self.position = nn.Linear(hidden, 25)
        self.termination = nn.Linear(hidden, 1)

    def forward(self, inputs):
        hidden = self.features(inputs)
        return self.position(hidden), self.termination(hidden).squeeze(-1)

    def save(self, path: Path, seed: int, epoch: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(version=1, representation=self.representation, hidden=self.hidden,
                        grid=5, order="row-major", actions=[a.name for a in ACTIONS],
                        seed=seed, epoch=epoch, weights=self.state_dict()), path)

    @classmethod
    def load(cls, path: Path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if (data["version"], data["grid"], data["order"], data["actions"]) != (
                1, 5, "row-major", [a.name for a in ACTIONS]):
            raise ValueError("Incompatible world model encoding")
        model = cls(data["representation"], data["hidden"])
        model.load_state_dict(data["weights"])
        return model.eval()
