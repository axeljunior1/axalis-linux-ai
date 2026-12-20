import unittest
from src.axalis_ai.evaluation.intent_bench import normalize, score


class Comparison(unittest.TestCase):
    def test_mask(self):
        self.assertEqual(normalize('Lis "mon fichier.txt"'),normalize("Lis essais/a.txt"))
        self.assertNotEqual(normalize("avec doublons"),normalize("sans doublons"))

    def test_correct_label_wrong_argument(self):
        row = dict(kind="command",intent="cat",command="cat -- a.txt")
        counts = score([("test",row,{"p":"b.txt"})],["cat"],{"cat":["cat","--","@p"]})
        self.assertEqual((counts["intent"],counts["command"],counts["wrong_command"]),(1,0,1))

    def test_dialogue(self):
        row = dict(kind="command",intent="cat",command="cat -- a.txt")
        counts = score([("test",row,{})],["decline"],{"decline":["@decline"]})
        self.assertEqual((counts["false_decline"],counts["wrong_command"]),(1,0))

    def test_missing_prediction(self):
        with self.assertRaises(ValueError):
            score([("test",{}, {})],[],{})
