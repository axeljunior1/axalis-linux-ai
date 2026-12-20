from collections import Counter
import unittest
from src.axalis_ai.data.v344 import generate, norm
from src.axalis_ai.data.v25.check import checked


class Variantes(unittest.TestCase):
    def test_reserved(self):
        rows = list(generate(True))
        self.assertEqual(Counter(r["kind"] for r in rows),dict(command=201,decline=20,clarify=20))
        self.assertEqual(len({r["id"] for r in rows}),241)
        self.assertEqual(len({norm(r["instruction"]) for r in rows}),241)

    def test_training(self):
        rows = list(generate(False))
        self.assertEqual(len(rows),312)
        self.assertEqual(len({r["id"] for r in rows}),312)
        counts = Counter(r.get("intent") for r in rows)
        for a,b in (("sort","unique"),("cat","numbered"),("words","bytes"),("lines","words")):
            self.assertEqual(counts[a],counts[b])
            self.assertGreater(counts[a],0)

    def test_separation(self):
        def paths(test):
            return {r["args"]["p"] for r in generate(test) if r.get("args")}
        self.assertFalse(paths(True) & paths(False))

    def test_references(self):
        for test in (False,True):
            for r in generate(test):
                if r["kind"]=="command":
                    self.assertEqual(checked(r),r["command"])
