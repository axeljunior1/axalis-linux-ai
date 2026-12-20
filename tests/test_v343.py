import unittest
from src.axalis_ai.inference.guard343 import resolve, DIALOGUE, grep_args
from src.axalis_ai.data.v343 import fetch


class Consolidation(unittest.TestCase):
    def test_reverse(self):
        patterns = {"grep":["grep","-F","--","@q","@p"]}
        for q in ['Dans "mes notes.txt" cherche "x y"', 'Cherche "x y" dans "mes notes.txt"']:
            self.assertEqual(resolve(q,"grep",{},patterns),"grep -F -- 'x y' 'mes notes.txt'")

    def test_uncertain(self):
        self.assertEqual(grep_args("arg arg",["a","b"]),{})
        self.assertEqual(resolve("Compte les mots ou les lignes de a.txt","words",{},{}),DIALOGUE["clarify"])

    def test_write(self):
        self.assertEqual(resolve("Supprime a.txt","cat",{},{}),DIALOGUE["decline"])

    def test_quoted(self):
        self.assertEqual(resolve('Montre "mon fichier.txt"',"cat",{},{"cat":["cat","--","@p"]}),
                         "cat -- 'mon fichier.txt'")

    def test_split(self):
        train,val = (fetch(k) for k in ("extra","validation"))
        self.assertEqual((len(train),len(val)),(294,241))
        self.assertFalse({r["instruction"] for r in train}.intersection(r["instruction"] for r in val))
