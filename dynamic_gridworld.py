"""Fully observable maps with safe switches at decision boundaries."""

from collections import deque
from random import Random

from evaluate_online_adaptation import layouts
from evaluate_planning import environments, original_maps
from evaluate_neural_transfer import TARGETS
from gridworld import GridWorld
from world_model import ACTIONS, CELLS, GOALS


def connected(blocks):
    free = set(CELLS) - set(blocks)
    queue = deque([(0, 0)])
    seen = set(queue)
    while queue:
        row, col = queue.popleft()
        for action in ACTIONS:
            dr, dc = action.value
            dest = row + dr, col + dc
            if dest in free and dest not in seen:
                seen.add(dest)
                queue.append(dest)
    return seen == free and seen.issuperset(GOALS)


def prior_maps():
    used = {tuple(sorted(c.get("obstacles", []))) for c in TARGETS.values()}
    used.update(b for _, _, b in environments())
    used.update(b for _, _, b in original_maps())
    used.update(b for _, _, b, _ in layouts())
    return used


def pairs(count=6, seed=10100):
    rng = Random(seed)
    used = prior_maps()
    cells = [p for p in CELLS if p not in GOALS and p != (0, 0)]
    for _ in range(count):
        while True:
            a = tuple(sorted(rng.sample(cells, rng.randint(2, 6))))
            b = tuple(sorted(set(a) ^ set(rng.sample(cells, rng.randint(1, 2)))))
            if (2 <= len(b) <= 6 and a not in used and b not in used
                    and connected(a) and connected(b)):
                break
        used.update((a, b))
        yield {"A": a, "B": b}


class DynamicGridWorld(GridWorld):
    def __init__(self, goal, maps, schedule=(0, 100, 200, 300)):
        if not schedule or schedule[0] != 0 or sorted(set(schedule)) != list(schedule):
            raise ValueError("Expected increasing phase starts from zero")
        self.maps = {k: tuple(sorted(set(v))) for k, v in maps.items()}
        for blocks in self.maps.values():
            GridWorld(goal=goal, obstacles=blocks)
            if set(blocks).intersection(GOALS):
                raise ValueError("A standard goal cannot be blocked")
        super().__init__(goal=goal, obstacles=self.maps["A"])
        self.schedule = schedule
        self.completed = self.phase = self.realized = 0
        self.active = "A"
        self.events = []
        self.reward = 0.0

    @property
    def requested(self):
        return "AB"[self.phase % 2]

    def prepare(self):
        """Called before an action or boundary measurement, never after final action."""
        t = self.completed
        if self.phase + 1 < len(self.schedule) and self.schedule[self.phase + 1] == t:
            self.phase += 1
            self.events.append(dict(phase=self.phase, requested=t, target=self.requested,
                                    actual=None, delay=None, status="unrealized"
                                    if self.active != self.requested else "already_active"))
        if self.active == self.requested or self.position in self.maps[self.requested]:
            return False
        self.active = self.requested
        self._obstacles = frozenset(self.maps[self.active])
        self.realized += 1
        event = self.events[-1]
        event.update(actual=t, delay=t - event["requested"], status="switched")
        return True

    def step(self, action):
        self.prepare()
        result = super().step(action)
        self.completed += 1
        self.reward += result.reward
        return result
