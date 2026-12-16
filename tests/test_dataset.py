import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from src.axalis_ai.data.prepare import ROOT, build, collect, prepare, read_lines, sha


class TestDataset(unittest.TestCase):
    def setUp(self):
        self.rows = collect(ROOT)
        self.plan = json.loads((ROOT / "configs/splits.json").read_text(encoding="utf-8"))

    def test_order_and_counts(self):
        parts = prepare(self.rows, self.plan)
        self.assertEqual(parts, prepare(self.rows[::-1], self.plan))
        self.assertEqual([len(parts[s]) for s in ("train", "validation", "test")],
                         [25, 3, 3])

    def test_duplicate(self):
        copy = dict(self.rows[0], id="extra", instruction=self.rows[0]["instruction"]+" ")
        self.plan["navigation"]["ids"].append("extra")
        self.assertEqual(len(prepare(self.rows+[copy], self.plan)["train"]), 25)
        copy["command"] = "ls"
        with self.assertRaisesRegex(ValueError, "contradictoires"):
            prepare(self.rows+[copy], self.plan)

    def test_contamination(self):
        for key in ("group", "intent", "command", "instruction"):
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                rows[-1][key] = rows[26][key]
                with self.assertRaisesRegex(ValueError, "Fuite"):
                    prepare(rows, self.plan)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            prepare(self.rows[:-1], self.plan)
        self.plan["archives"]["ids"].append(self.rows[0]["id"])
        with self.assertRaisesRegex(ValueError, "multiple"):
            prepare(self.rows, self.plan)

    def test_invalid(self):
        for key, value in (("command", " "), ("instruction", "a\nb"),
                           ("shell", "cmd"), ("modifies_state", True)):
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                rows[0][key] = value
                with self.assertRaisesRegex(ValueError, "invalide"):
                    prepare(rows, self.plan)

    def test_artifacts(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            report = build(output=out)
            self.assertEqual(report, build(output=out))
            for name, digest in report["files"].items():
                self.assertEqual(sha((out/name).read_bytes()), digest)
            text = (out/"train/pretrain.txt").read_text(encoding="utf-8")
            self.assertIn("cat -- 'mon été.txt'", text)
            train = read_lines(out/"train/sft.jsonl")
            self.assertEqual(text.splitlines()[0], train[0]["instruction"])
            self.assertEqual(text.strip().split("\n\n"),
                             [r["instruction"]+"\n"+r["response"] for r in train])
            for split in ("validation", "test"):
                for r in read_lines(out/split/"sft.jsonl"):
                    self.assertNotIn(r["instruction"], text)
                    self.assertNotIn(r["response"].splitlines()[0], text.splitlines())

    def test_frozen_test(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("data/sources.jsonl", "data/fixtures/linux.jsonl",
                         "configs/splits.json", "reports/dataset-v1.json"):
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT/name).read_bytes())
            self.rows[26]["instruction"] += " (modifié)"
            (root/"data/fixtures/linux.jsonl").write_text(
                "\n".join(map(json.dumps, self.rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "modifié"):
                build(root)
            self.assertFalse((root/"data/processed").exists())
