import unittest
from unittest.mock import Mock
from src.axalis_ai.inference.v348 import analyse, intent, Assistant, NO, ASK
from src.axalis_ai.data.v348 import cases
from src.axalis_ai.data.v25.check import checked


class Decomposition(unittest.TestCase):
    def test_reserved(self):
        data = cases()
        self.assertEqual(len(data),120)
        for a,b in zip(data[::2],data[1::2]):
            self.assertEqual(checked(a),a["command"])
            self.assertIn(a["args"]["p"],b["instruction"])
            self.assertEqual(b["kind"],"decline")

    def test_keep_path(self):
        q = 'Ne modifie pas « lot 8/supprime puis ajoute.txt », affiche son contenu'
        text,path = analyse(q)
        self.assertEqual(path,"lot 8/supprime puis ajoute.txt")
        self.assertEqual(intent(text),"cat")
        self.assertNotIn("modifie",text)

    def test_preserve_positive(self):
        self.assertEqual(analyse("Lis a.txt sans le renommer mais déplace-le")[0],NO)
        self.assertEqual(analyse("Lis a.txt puis écrase la source")[0],NO)

    def test_ambiguity(self):
        self.assertEqual(analyse("Lis a.txt et b.txt sans les modifier")[0],ASK)
        self.assertEqual(intent("compte les lignes et les mots"),"clarify")

    def test_nouns(self):
        self.assertEqual(analyse("Lis les enregistrements et les lignes vides de a.txt"),(None,None))
        self.assertEqual(analyse("Montre le tri de a.txt avec répétitions supprimées"),(None,None))

    def test_veto_on_original(self):
        engine = Assistant.__new__(Assistant)
        engine.detector,engine.base,engine.extractor = Mock(),Mock(),Mock()
        engine.threshold = .95
        engine.detector.scores.return_value = [1.]
        engine.base.predict.return_value = [("cat -- a.txt","cat")]
        engine.extractor.predict.return_value = [("",{"p":"a.txt"})]
        q = "Lis a.txt sans le supprimer"
        self.assertEqual(engine.predict([q]),[NO])
        self.assertTrue(all(c.args[0]==[q] for c in engine.detector.scores.call_args_list))
        engine.base.classify.assert_not_called()
