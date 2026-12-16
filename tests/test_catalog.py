import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return [json.loads(line) for line in (ROOT / name).read_text(
        encoding="utf-8").splitlines()]


class TestCatalogue(unittest.TestCase):
    def setUp(self):
        self.rows = read("data/fixtures/linux.jsonl")
        self.catalog = read("data/catalog.jsonl")
        self.sources = read("data/sources.jsonl")

    def test_scope(self):
        self.assertEqual(len(self.catalog), 50)
        self.assertEqual(len({c["command"] for c in self.catalog}), 50)
        for c in self.catalog:
            self.assertIn(c["status"], {"tested", "planned", "restricted"})
            self.assertTrue(all(c["intents"]) and c["intents"])
        tested = {c["command"]: set(c["intents"]) for c in self.catalog
                  if c["status"] == "tested"}
        observed = {}
        for row in self.rows:
            observed.setdefault(row["command"].split()[0], set()).add(row["intent"])
        self.assertEqual(observed, tested)

    def test_provenance(self):
        sources = {s["id"]: s for s in self.sources}
        self.assertEqual(len(sources), len(self.sources))
        for row in self.rows:
            source = sources[row["source"]]
            self.assertIn("data/fixtures/linux.jsonl", source["files"])
            for key in ("date", "origin", "license", "revision"):
                self.assertTrue(source[key].strip())

    def test_examples(self):
        for key in ("id", "instruction"):
            self.assertEqual(len({r[key].strip().casefold() for r in self.rows}),
                             len(self.rows))
        groups = {}
        for r in self.rows:
            self.assertIs(r["modifies_state"], False)
            self.assertEqual((r["shell"], r["platform"]), ("bash", "debian-kali"))
            self.assertRegex(r["id"], r"^linux-[0-9]{6}$")
            for key in ("instruction", "command", "explanation", "intent", "group"):
                self.assertTrue(r[key].strip())
            self.assertEqual(groups.setdefault(r["intent"], r["group"]), r["group"])

    def test_reviewed_commands(self):
        # Comparaison de texte uniquement. Ne jamais exécuter le JSONL.
        script = (ROOT / "scripts/debian.sh").read_text(encoding="utf-8")
        cases = re.findall(r"^# (\d+)\nresult=\$\((.+)\)$", script, re.M)
        self.assertEqual(cases, [(str(int(r["id"].split("-")[1])), r["command"])
                                 for r in self.rows])
        self.assertEqual(re.findall(r"^check (\d+) ", script, re.M),
                         [n for n, _ in cases])
        self.assertGreaterEqual(len(cases), 30)
