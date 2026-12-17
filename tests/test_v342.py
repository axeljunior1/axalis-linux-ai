import shlex
import unittest
from src.axalis_ai.inference.guard342 import filter_line
from src.axalis_ai.model.intent342 import features,render
from src.axalis_ai.training.v342 import actions,expected,DIALOGUE
from src.axalis_ai.data.v342 import read,load,PAIRS
from src.axalis_ai.evaluation.v342 import measure


class TestsV342(unittest.TestCase):
    def test_literal_option(self):
        row = dict(kind="command",args=dict(q="-F",p="a.txt"),command="grep -F -- -F a.txt")
        self.assertEqual(actions(row),["grep","-F","--","@q","@p"])
        self.assertEqual(render(actions(row),row["args"]),row["command"])

    def test_complete_commands(self):
        for row in load("train")+read("extra"):
            args = {k:str(v) for k,v in row.get("args",{}).items()}
            self.assertEqual(render(actions(row),args),expected(row))

    def test_negation(self):
        self.assertIn("neg:doublons",features("Trie « a.log » sans les doublons"))
        self.assertNotIn("neg:doublons",features("Trie « sans doublons.log »"))
        self.assertEqual(features("Lis « projet/fin.md »"),features("Lis « debut.txt »"))

    def test_missing_and_special(self):
        self.assertEqual(render(["wc","-c","<","@p"],{}),DIALOGUE["clarify"])
        self.assertEqual(render(["tail","-n","@n"],{"n":"3\n4"}),DIALOGUE["clarify"])
        value = "dossier/l'été; prix.txt"
        self.assertEqual(shlex.split(render(["cat","--","@p"],{"p":value})),["cat","--",value])

    def test_contrasts(self):
        data = read("validation")
        indexed = {(r["intent"],r["case"]):r for r in data if r.get("args")}
        for keys in PAIRS:
            for i in range(10):
                items = [indexed[k,i] for k in keys]
                self.assertEqual(len({r["command"] for r in items}),len(keys))
                self.assertTrue(all(r["args"]==items[0]["args"] for r in items))
        answers = [expected(r) for r in data]
        self.assertEqual(sum(measure(data,answers)["groups"].values()),70)
        answers[0] = DIALOGUE["clarify"]
        self.assertEqual(sum(measure(data,answers)["groups"].values()),69)

    def test_filter(self):
        self.assertEqual(filter_line("Trie « test.txt » sans supprimer les doublons.","sort"),"sort")
        self.assertEqual(filter_line("Supprime « test.txt ».","sort"),DIALOGUE["decline"])
        self.assertEqual(filter_line("Lis « corbeille.txt ».","cat"),"cat")
        self.assertEqual(filter_line("Compte les lignes ou les mots de « test.txt ».","wc"),
                         DIALOGUE["clarify"])
