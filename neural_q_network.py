"""Coordinate regression with outputs ordered UP, DOWN, LEFT, RIGHT."""

from pathlib import Path
from random import Random

import torch
from torch import nn

from gridworld import Action, GridWorld, Position

ACTIONS = tuple(Action)
ACTION_NAMES = [action.name for action in ACTIONS]
DIMENSIONS = {"position": 2, "goal": 4, "blocked": 8}


def observation(world: GridWorld, position: Position, encoder: str) -> tuple[float, ...]:
    """Encode observable coordinates and optionally the four adjacent collisions."""
    config = world.configuration()
    rows, columns = config["rows"], config["columns"]
    features = []
    for row, column in (position, config["goal"]):
        features.extend((row / max(1, rows - 1), column / max(1, columns - 1)))
    if encoder == "blocked":
        for action in ACTIONS:
            dr, dc = action.value
            r, c = position[0] + dr, position[1] + dc
            free = 0 <= r < rows and 0 <= c < columns and (r, c) not in config["obstacles"]
            features.append(float(not free))
    return tuple(features[:DIMENSIONS[encoder]])


class NeuralQNetwork(nn.Module):
    def __init__(self, rows: int, columns: int, encoder: str = "position") -> None:
        super().__init__()
        self.rows = rows
        self.columns = columns
        self.encoder = encoder
        self.layers = nn.Sequential(
            nn.Linear(DIMENSIONS[encoder], 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, len(ACTIONS)),
        )

    def encode(self, position: Position) -> torch.Tensor:
        row, column = position
        return torch.tensor([row / max(1, self.rows - 1), column / max(1, self.columns - 1)],
                            dtype=torch.float32)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.layers(coordinates)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(version=2, encoder=self.encoder, rows=self.rows, columns=self.columns,
                        actions=ACTION_NAMES, weights=self.state_dict()), path)

    @classmethod
    def load(cls, path: Path) -> "NeuralQNetwork":
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["version"] not in (1, 2) or data["actions"] != ACTION_NAMES:
            raise ValueError("Unsupported model version or action order")
        encoder = "position" if data["version"] == 1 else data["encoder"]
        model = cls(data["rows"], data["columns"], encoder)
        model.load_state_dict(data["weights"])
        return model.eval()


class NeuralAgent:
    def __init__(self, model: NeuralQNetwork, seed: int) -> None:
        self.model = model.eval()
        self._rng = Random(seed)

    @torch.inference_mode()
    def best_actions(self, position: Position) -> list[Action]:
        values = self.model(self.model.encode(position)).tolist()
        best = max(values)
        return [action for action, value in zip(ACTIONS, values) if value == best]

    def select_action(self, position: Position) -> Action:
        return self._rng.choice(self.best_actions(position))
