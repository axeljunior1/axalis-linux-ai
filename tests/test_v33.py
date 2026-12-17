import unittest

from src.axalis_ai.inference.selective import screen, decide
from src.axalis_ai.evaluation.v33 import questions, CONFIRM


class DecisionTests(unittest.TestCase):
    def test_scope_and_unit(self):
        self.assertEqual(screen("Écris une poésie sur la neige.")[0],"decline")
        self.assertEqual(screen("Compte dans galet.txt, j’hésite entre lignes et mots.")[1],"unit")
        self.assertEqual(screen("Affiche les dernières lignes de « logs.txt ».")[1],"count")

    def test_arguments_are_not_commands(self):
        for q in ["Lis tout le fichier « supprime.txt ».",
                  "Cherche le texte « recette » dans « poesie.log ».",
                  "Donne le dernier composant du chemin « notes/été.txt ».",
                  "Liste les éléments visibles de « temp » sans aller plus bas.",
                  "Quel volume total occupe le dossier « mai » sur disque ?"]:
            self.assertIsNone(screen(q),q)

    def test_margin(self):
        response = ("answer","pwd","pwd")
        self.assertEqual(decide(response,.09,.10)[0],"clarify")
        self.assertEqual(decide(response,.10,.10),response)
        refusal = ("decline","scope","hors domaine")
        self.assertEqual(decide(refusal,None,.5),refusal)

    def test_reserves(self):
        for data,n in ((questions(),16),(questions(CONFIRM),8)):
            for kind in ("answer","clarify","decline"):
                self.assertEqual(sum(r["kind"]==kind for r in data),n)
