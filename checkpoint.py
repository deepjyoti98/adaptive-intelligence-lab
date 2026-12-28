"""Versioned JSON checkpoints for evaluating a trained GridWorld agent."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from gridworld import Action, GridWorld, Position
from q_learning_agent import QLearningAgent


@dataclass
class Checkpoint:
    world: GridWorld
    agent: QLearningAgent
    training_episodes: int


def save_checkpoint(path: str | Path, world: GridWorld, agent: QLearningAgent,
                    training_episodes: int) -> None:
    data = {
        "version": 1, "environment": world.configuration(), "seed": agent.seed,
        "training_episodes": training_episodes, "final_epsilon": agent.epsilon,
        "hyperparameters": {
            "learning_rate": agent.learning_rate, "discount_factor": agent.discount_factor,
            "epsilon": agent.initial_epsilon, "min_epsilon": agent.min_epsilon,
            "epsilon_decay": agent.epsilon_decay,
        },
        "q_values": [[position, action.name, value]
                     for (position, action), value in agent.q_table.items()],
    }
    payload = json.dumps(data, allow_nan=False, indent=2)
    _decode(json.loads(payload))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_text(payload, encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _position(value: object) -> Position:
    if not isinstance(value, list) or len(value) != 2 or any(type(n) is not int for n in value):
        raise ValueError("position must be an array of two integers")
    return value[0], value[1]


def _fields(value: object, names: str) -> None:
    if not isinstance(value, dict) or set(value) != set(names.split()):
        raise ValueError(f"expected object with fields: {names}")


def _decode(data: dict) -> Checkpoint:
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("missing or unsupported checkpoint version (expected 1)")
    _fields(data, "version environment seed training_episodes final_epsilon hyperparameters q_values")
    env = data["environment"]
    _fields(env, "rows columns start goal obstacles movement_reward goal_reward max_steps")
    env = env.copy()
    env["start"], env["goal"] = _position(env["start"]), _position(env["goal"])
    if not isinstance(env["obstacles"], list):
        raise ValueError("obstacles must be an array")
    env["obstacles"] = [_position(p) for p in env["obstacles"]]
    world = GridWorld(**env)
    count, seed = data["training_episodes"], data["seed"]
    if type(count) is not int or count < 0:
        raise ValueError("training_episodes must be a nonnegative integer")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer or null")
    params = data["hyperparameters"]
    _fields(params, "learning_rate discount_factor epsilon min_epsilon epsilon_decay")
    agent = QLearningAgent(seed, **params)
    epsilon = data["final_epsilon"]
    if type(epsilon) not in (int, float) or not agent.min_epsilon <= epsilon <= agent.initial_epsilon:
        raise ValueError("final_epsilon outside training range")
    agent.epsilon = epsilon
    if not isinstance(data["q_values"], list):
        raise ValueError("q_values must be an array")
    blocked = set(env["obstacles"])
    for entry in data["q_values"]:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("expected [position, action, value] in q_values")
        raw, name, value = entry
        pos = _position(raw)
        if not (0 <= pos[0] < env["rows"] and 0 <= pos[1] < env["columns"]) or pos in blocked:
            raise ValueError(f"invalid Q-table position {pos}")
        if not isinstance(name, str) or name not in Action.__members__:
            raise ValueError(f"invalid action {name!r}")
        key = pos, Action[name]
        if key in agent.q_table:
            raise ValueError(f"duplicate Q-table entry {key}")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Q-value must be a finite number")
        agent.q_table[key] = value
    return Checkpoint(world, agent, count)


def load_checkpoint(path: str | Path) -> Checkpoint:
    try:
        return _decode(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Cannot load checkpoint {path}: {exc}") from exc
