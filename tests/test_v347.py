import unittest
from src.axalis_ai.model.detector347 import contexts, combine, Detector, DIALOGUE
from src.axalis_ai.data.v347 import pairs, shapes
from src.axalis_ai.data.v25.check import checked


class DetectorTests(unittest.TestCase):
    def test_isolated(self):
        seen = set()
        for part,n in (("extra",180),("validation",60),("test",120)):
            data = pairs(part)
            self.assertEqual(len(data),n)
            self.assertFalse(seen & shapes(data))
            seen.update(shapes(data))
            for a,b in zip(data[::2],data[1::2]):
                self.assertEqual(checked(a),a["command"])
                self.assertEqual(b["kind"],"decline")
                self.assertIn(a["args"]["p"],b["instruction"])

    def test_mask(self):
        self.assertEqual(contexts('Affiche "supprime le fichier.txt"'),[])
        self.assertEqual(Detector().scores(["Lis a.txt"]),[0.0])

    def test_scope(self):
        flags = contexts("sans le supprimer mais renomme-le")
        self.assertEqual([x[0] for x in flags],[True,False])
        flags = contexts("sans le supprimer ni le renommer")
        self.assertEqual([x[0] for x in flags],[True,True])

    def test_veto(self):
        lines = ["cat -- a",DIALOGUE["decline"],"cat -- b"]
        self.assertEqual(combine(lines,[.1,0.,.95],.95),lines[:2]+[DIALOGUE["decline"]])
        with self.assertRaises(ValueError):
            combine(lines,[],.95)
