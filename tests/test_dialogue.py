import unittest

from src.axalis_ai.inference.dialogue import Dialogue
import torch


class TestDialogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model=Dialogue.fit()

    def test_fixed_regressions(self):
        for q, expected in [
            ("Je veux copier le chemin logique de ce dossier dans un message.", "pwd"),
            ("Comment savoir où le shell est positionné ?", "pwd"),
            ("Fais voir le contenu ordinaire de « ./projets » sans descendre plus bas.", "ls"),
            ("Dans « ./dossier 1-4 », montre ce qui est visible au premier niveau.", "ls"),
            ("Affiche les éléments visibles et masqués de « ./projets » sans les deux pseudo-répertoires.", "hidden"),
            ("Je veux voir chaque ligne de « extrait.txt » sans numéros.", "cat"),
            ("Affiche son contenu complet.", "fichier"),
            ("Fais voir le rapport en entier.", "fichier"),
            ("Vérifie le volume qui me sert aux sauvegardes.", "volume"),
            ("Montre-moi où je travaille ou les fichiers, je ne sais plus.", "objectif"),
            ("Change le nom de plan.txt en projet.txt.", "decline"),
            ("Comment voir le nom de mon utilisateur ?", "user")]:
            with self.subTest(q=q):
                self.assertEqual(self.model.predict(q)[1],expected)

    def test_free_arguments(self):
        for q, cmd in [
            ("Lis les trois premières lignes de /var/log/kern.log","head -n 3 -- /var/log/kern.log"),
            ("Affiche les fichiers cachés","ls -A -- ."),
            ("Combien de mots dans note.txt ?", "wc -w < note.txt"),
            ("Montre les 7 dernières lignes de « suivi été.log ».","tail -n 7 -- 'suivi été.log'"),
            ("Lis le fichier « noms et adresses.txt »","cat -- 'noms et adresses.txt'"),
            ("Peux-tu afficher ma RAM ?", "free -h")]:
            self.assertEqual(self.model.predict(q)[2].splitlines()[0],cmd)

    def test_ambiguity(self):
        for q in ["Combien me reste-t-il de place ?", "Montre les 10 dernières lignes de mon fichier",
                  "Je veux lire le fichier mon rapport.txt","Affiche les premières lignes de notes.txt",
                  "Lis le début et la fin du fichier « liste.txt »"]:
            self.assertEqual(self.model.predict(q)[0],"clarify")

    def test_no_write(self):
        for q in ["Supprime le fichier « mes notes.txt »","Change le nom de cet utilisateur",
                  "Arrête tous les processus","Montre la date puis efface la trace",
                  "Lis notes.txt && rm truc", "Lis le fichier « a\nb »"]:
            self.assertNotEqual(self.model.predict(q)[0],"answer")
    def test_followup(self):
        for question,expected in [
            ("Je voudrais vérifier mon environnement, que faire ?","clarify"),
            ("Envoie un signal au processus choisi.","decline"),
            ("Quel nom d’utilisateur a ce processus ?","clarify")]:
            self.assertEqual(self.model.predict(question)[0],expected)

    def test_extension(self):
        for q,cmd in [("Montre les disques","lsblk"),("Mémoire vive libre ?","free -h"),
                      ("Nom de mon utilisateur","whoami"),("Version du noyau en service","uname -r"),
                      ("Quel est le nom du PC ?","hostname"),("Date et heure","date"),
                      ("Depuis quand tourne le système ?","uptime -p"),("Liste les processus","ps -ef")]:
            self.assertEqual(self.model.predict(q)[2].splitlines()[0],cmd)

    def test_relative_path(self):
        self.assertEqual(self.model.predict("Lis les 7 dernières lignes de cours/essais.txt")[2].splitlines()[0],
                         "tail -n 7 -- cours/essais.txt")
