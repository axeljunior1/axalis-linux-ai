import unittest
from collections import Counter
import torch
from src.axalis_ai.model.intent342 import Intent, features
from src.axalis_ai.evaluation.v345 import probe, pairs, expected, rank
from src.axalis_ai.inference.compact345 import Compact


class Balance(unittest.TestCase):
    def test_probe(self):
        rows = probe()
        self.assertEqual(len({r["instruction"] for r in rows}),90)
        self.assertEqual(Counter(r["kind"] for r in rows),dict(command=70,decline=10,clarify=10))
        for i in range(0,70,10):
            for a,b in zip(rows[i:i+5],rows[i+5:i+10]):
                self.assertEqual(a["args"],b["args"])
                self.assertNotEqual(a["command"],b["command"])

    def test_pairs(self):
        rows = probe()
        correct = list(map(expected,rows))
        self.assertEqual(pairs(rows,correct),[5]*7)
        correct[0] = correct[5]
        self.assertEqual(sum(pairs(rows,correct)),34)
        with self.assertRaises(ValueError):
            pairs(rows,correct[:-1])

    def test_rank(self):
        self.assertGreater(rank(dict(a=4,b=4)),rank(dict(a=3,b=5)))
        self.assertGreater(rank(dict(a=3,b=6)),rank(dict(a=4,b=4)))

    def test_cpu(self):
        qs = ["Montre les fichiers de test/a.txt","Autre chose","","Lis test/b.txt"]
        vocab = {s:i for i,s in enumerate(sorted(set(features(qs[0]))),1)}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            net = Intent(vocab,dict(a=[],b=[],c=[]))
            with self.assertRaises(ValueError):
                Compact(net)
            fast = Compact(net.eval())
            self.assertEqual(net.classify(qs),list(map(fast.predict_one,qs)))
            empty = Intent({},dict(a=[],b=[])).eval()
            self.assertEqual(empty.classify(qs),list(map(Compact(empty).predict_one,qs)))
