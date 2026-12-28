"""Check the portable replay without PyTorch or the ignored experiment archives."""

import json
from pathlib import Path
import unittest

from gridworld import Action, GridWorld


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
        data = page.split('<script id="traces" type="application/json">')[1].split("</script>")[0]
        cls.cases = json.loads(data)["cases"]

    def test_every_recorded_move(self):
        for case in self.cases:
            self.assertEqual(set(case["traces"]), {"uniform", "anchor", "memory", "frozen"})
            for frames in case["traces"].values():
                self.assertEqual(len(frames), 400)
                position = 0
                steps = 0
                for active, start, action, path, actual, reward, end, timeout in frames:
                    self.assertEqual(start, position)
                    self.assertTrue(1 <= len(path) <= 5)
                    self.assertTrue(all(0 <= p < 25 for p in path))
                    if end:
                        self.assertEqual(len(path), 1)
                    world = GridWorld(start=divmod(start, 5), goal=divmod(case["goal"], 5),
                                      obstacles=[divmod(p, 5) for p in case["maps"][active]])
                    result = world.step(Action[action])
                    steps += 1
                    self.assertEqual(result.position, divmod(actual, 5))
                    self.assertEqual(result.reward, reward)
                    self.assertEqual(timeout, steps == 100 and not result.terminated)
                    position = actual
                    if timeout or result.terminated:
                        position = steps = 0

    def test_recorded_examples(self):
        first, second = self.cases
        for frames in first["traces"].values():
            _, start, action, path, actual, *_ = frames[9]
            self.assertEqual((start, action, path[0], actual), (1, "DOWN", 6, 1))
        self.assertNotEqual(first["traces"]["frozen"][10][2], first["traces"]["memory"][10][2])
        for method, goals in (("anchor", 0), ("uniform", 11)):
            self.assertEqual(sum(f[5] == 10 for f in second["traces"][method]), goals)
