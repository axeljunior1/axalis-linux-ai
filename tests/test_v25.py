import json
import unittest

from src.axalis_ai.data.v25.build import ROOT, SETS, BASE, REPORT, audit, generate, norm
from src.axalis_ai.data.v25.check import checked, fixture


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.dropped = audit(generate())

    def test_splits(self):
        self.assertEqual(self.dropped, 0)
        self.assertGreaterEqual(len(self.data["train"]), 5000)
        for split in SETS:
            rows = self.data[split]
            self.assertEqual(len({r["intent"] for r in rows if "intent" in r}), 30)
            self.assertEqual({r["kind"] for r in rows}, {"command","clarify","decline"})
            for row in rows:
                if row["kind"] == "command":
                    checked(row)
                    for arg in row["args"].values():
                        self.assertIn(str(arg), row["instruction"])

    def test_previous_holdouts(self):
        train = {norm(r["instruction"]) for r in self.data["train"]}
        for name in ("v2/test","v2/validation","v21/final","v21/confirmation"):
            path = BASE.parent/(name+".jsonl")
            for line in path.read_bytes().splitlines():
                self.assertFalse(norm(json.loads(line)["instruction"]) in train, line)

    def test_guardrails(self):
        row = self.data["train"][0]
        self.assertEqual(audit([("train",row)]*2)[1],1)
        for split, change in [("train",dict(response="non")), ("test",dict(instruction="autre")),
                              ("test",dict(group="nouveau",instruction="question"))]:
            with self.assertRaises(ValueError):
                audit([("train",row),(split,dict(row,**change))])
        for change in (dict(command="echo x"),dict(args={"p":"../x"})):
            with self.assertRaises(ValueError):
                checked(dict(row,**change))

    def test_literal_repeat(self):
        self.assertEqual(fixture("a/b","été")[1]["grep"],"été matin\nété matin\nmotif été")

    def test_reports(self):
        self.assertGreaterEqual(json.loads(REPORT.read_bytes())["tokens"],250000)
        for entry in json.loads((BASE/"references.json").read_bytes()):
            self.assertEqual(entry["use"],"reference_only")
            self.assertTrue(entry["license"] and entry["url"] and len(entry["sha256"])==64)
