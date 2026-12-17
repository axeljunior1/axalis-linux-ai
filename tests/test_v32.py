import unittest

from src.axalis_ai.evaluation.v32 import held, split_check
from src.axalis_ai.inference.context import numbers, cues, Context
from src.axalis_ai.training.v32 import additions


class ContextTests(unittest.TestCase):
    def test_numeric(self):
        self.assertEqual(numbers("les dix-sept premières lignes"),"les 17 premières lignes")
        self.assertEqual(numbers("douze dernières lignes"),"12 dernières lignes")
        for text in ['« dix lignes »','"deux lignes"','trois.log','vingt-deux lignes','neuf dossiers']:
            self.assertEqual(numbers(text),text)

    def test_hints(self):
        a,b = cues("Cherche le texte « a.log » dans « b.log »")
        self.assertTrue(a[1] and b[0])
        self.assertEqual(cues("Cherche le texte « b.log » dans « a.log »"),[a,b])

    def test_context_switch(self):
        q = "Affiche douze lignes de « un.log »"
        model = Context({})
        self.assertEqual(model.encode(q)[2],["12","un.log"])
        model.context = False
        self.assertEqual(model.encode(q)[2],["un.log"])
        self.assertFalse(any(model.encode(q)[1][0][5:]))

    def test_independent(self):
        data = list(held())
        split_check(data)
        self.assertEqual(len(data),144)
        self.assertEqual(len(list(additions())),672)
        self.assertEqual(sum("n" in r["args"] for r in data),48)
        self.assertEqual(sum("q" in r["args"] for r in data),36)

    def test_no_argument(self):
        self.assertIn(Context({}).eval().predict("Quel utilisateur ?")[0],
                      ("answer","clarify","decline"))
