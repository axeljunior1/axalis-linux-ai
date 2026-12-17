import unittest
import shlex
import torch
from src.axalis_ai.model.segment import actions,labels,features,parts,SegmentNet
from src.axalis_ai.data.v341 import spans,load,ROLES
from src.axalis_ai.evaluation.v341 import classify


class TestsV341(unittest.TestCase):
    def test_exact_slice(self):
        row = dict(instruction="Les 34 dernières lignes de « l'été/lot 34.txt ».",
                   args={"p":"l'été/lot 34.txt","n":34})
        row["spans"] = spans(row)
        tokens = parts(row["instruction"])
        bounds = labels(row,tokens)
        for k,a,b in zip(ROLES,bounds[::2],bounds[1::2]):
            if k in row["args"]:
                self.assertEqual(row["instruction"][tokens[a-1][0]:tokens[b-1][1]],str(row["args"][k]))
            else:
                self.assertEqual((a,b),(0,0))

    def test_actions_roundtrip(self):
        for r in load("train"):
            if r["kind"]!="command":
                continue
            decoded = " ".join(shlex.quote(str(r["args"][w[1:]])) if w.startswith("@") else w
                               for w in actions(r))
            self.assertEqual(decoded,r["command"])

    def test_positions(self):
        for r in load("validation"):
            t = r["instruction"]
            for k,(a,b) in r["spans"].items():
                self.assertEqual(t[a:b],str(r["args"][k]))

    def test_metric(self):
        r = dict(instruction="lecture",args={"p":"abc"},command="cat -- abc")
        counts = classify([r],[("ls -- abc",{"p":"abc"})])["counts"]
        self.assertEqual((counts["command"],counts["span_p"],counts["p"]),(0,1,1))

    def test_padding(self):
        torch.manual_seed(1)
        net = SegmentNet({},["@end","cat","@p"]).eval()
        text = "Lis « contact.md »"
        self.assertEqual(net.predict([text])[0],net.predict([text,"Suite de mots "*8])[0])
        with self.assertRaises(ValueError):
            features("",{})
