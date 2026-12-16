import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from src.axalis_ai.inference.hybrid import Hybrid
from src.axalis_ai.tokenizer.v2 import fit, BPE, tokenizer, VOCAB2
from src.axalis_ai.training.v2 import GPT, config, Run, make, OUT, read_lines


class TestPhase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.hybrid = Hybrid.fit()

    def test_bpe(self):
        text = "L'été à Rennes. L'été à Rennes. 𐍈 --abc! " * 3
        self.assertEqual(fit(text).pairs,BPE.fit(text).pairs)
        tok = tokenizer()
        self.assertEqual(tok.decode(tok.encode(text)),text)

    def test_resume_v2(self):
        tok = tokenizer()
        cfg = config("micro")
        cfg["vocab_size"]=len(tok.table)
        data = make(tok,read_lines(OUT/"train/sft.jsonl")[:12])
        run = Run(GPT(cfg),data,4,0.001)
        run.vocab = VOCAB2
        run.advance()
        with TemporaryDirectory() as d:
            path=Path(d)/"demo.pt"
            run.save(path)
            restored=Run.resume(path,data,VOCAB2)
            run.advance()
            restored.advance()
            self.assertEqual(run.history,restored.history)
            for x,y in zip(run.model.parameters(),restored.model.parameters()):
                self.assertTrue(torch.equal(x,y))

    def test_slots(self):
        q = "Le journal est énorme. Peux-tu me montrer les 7 dernières lignes de « suivi été.log » ?"
        self.assertEqual(self.hybrid.predict(q)[2].splitlines()[0],"tail -n 7 -- 'suivi été.log'")
        self.assertEqual(self.hybrid.predict("Affiche les premières lignes de « agenda.txt ».")[0],"clarify")
        self.assertEqual(self.hybrid.predict("Supprime ce dossier.")[0],"decline")
        self.assertNotEqual(self.hybrid.predict("")[0],"answer")

    def test_quoting(self):
        q="Dans « l'été.txt », retrouve les lignes avec la chaîne « a.b » sans utiliser de regex."
        import shlex
        self.assertEqual(shlex.split(self.hybrid.predict(q)[2].splitlines()[0]),
                         ["grep","-F","--","a.b","l'été.txt"])
