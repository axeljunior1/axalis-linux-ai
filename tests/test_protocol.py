import json
import unittest
from src.axalis_ai.evaluation.protocol import BASE, LOCK, audit, read_lines, references, report


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.cards = json.loads((BASE/"catalog.json").read_text(encoding="utf-8"))
        self.test = read_lines(BASE/"test.jsonl")
        self.val = read_lines(BASE/"validation.jsonl")

    def test_locked(self):
        stats = report()
        self.assertEqual(stats["near_pairs"], [])
        self.assertEqual(stats, json.loads(LOCK.read_text(encoding="utf-8")))

    def test_leaks(self):
        for key in ("group", "instruction", "id"):
            with self.subTest(key=key):
                row = dict(self.val[0])
                row[key] = self.test[0][key]
                with self.assertRaises(ValueError):
                    audit(self.cards, {"test": self.test, "train": [row]})

    def test_unseen_phrasing_allowed(self):
        train = dict(self.test[0], id="train-1", group="travail-atelier",
                     instruction="Je prépare un atelier, comment afficher ma position absolue ?")
        audit(self.cards, {"test": self.test, "train": [train]})

    def test_arguments(self):
        card = next(c for c in self.cards if c["id"] == "head")
        self.assertEqual(references(card, {"p": "-mon été", "n": 7})[0],
                         "head -n 7 -- '-mon été'")
        for bad in ({"n": 7}, {"n": 0, "p": "a"}, {"n": True, "p": "a"}):
            with self.assertRaises(ValueError):
                references(card, bad)
