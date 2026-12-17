import shlex
import unittest
from src.axalis_ai.inference.pointer import parse, Pointer
from src.axalis_ai.evaluation.v31 import fresh, score
from src.axalis_ai.training.v31 import augment, rows
from src.axalis_ai.data.v25.build import norm


class CopyTests(unittest.TestCase):
    def test_segments(self):
        q = "Dernières 82 lignes de « messagerie/été 93.txt »."
        self.assertEqual(parse(q)[1],["82","messagerie/été 93.txt"])
        self.assertEqual(parse('Cherche "A.2" dans "dossier/notes"')[1],["A.2","dossier/notes"])

    def test_reserve(self):
        questions = list(fresh())
        self.assertEqual(len(questions),152)
        self.assertEqual(len({r["intent"] for r in questions}),19)
        train = rows("train")
        reserve = {norm(r["instruction"]) for r in questions}
        self.assertEqual(len(reserve),152)
        for r in train+list(augment(train)):
            self.assertNotIn(norm(r["instruction"]),reserve)
            if r.get("args"):
                self.assertTrue(set(map(str,r["args"].values())).issubset(parse(r["instruction"])[1]))

    def test_shell_arguments(self):
        for row in fresh():
            self.assertIn(row["args"]["p"],shlex.split(row["command"]))

    def test_refusal(self):
        model = Pointer({}).eval()
        self.assertEqual(model.predict("Supprime le fichier « a.txt »")[0],"decline")
        self.assertEqual(model.predict("lis « a\nb »")[0],"decline")

    def test_copy_is_not_success(self):
        r = next(iter(fresh()))
        result = score([r],lambda q:("answer","cat -- "+r["args"]["p"]))
        self.assertEqual(result["correct"]["p"],1)
        self.assertEqual(result["correct"]["command"],0)
