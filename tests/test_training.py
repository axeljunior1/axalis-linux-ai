import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from src.axalis_ai.training.train import Run, GPT, config, corpus, BPE


class TestResume(unittest.TestCase):
    def test_exact_resume(self):
        torch.set_num_threads(2)
        items = corpus(BPE.load())
        run = Run(GPT(config("micro")), items, 7, 0.001)
        run.advance()
        with TemporaryDirectory() as folder:
            path = Path(folder)/"step.pt"
            run.save(path)
            with self.assertRaises(ValueError):
                Run.resume(path, items[:-1])
            other = Run.resume(path, items)
            for _ in range(5):
                run.advance()
                other.advance()
            self.assertEqual(run.history, other.history)
            for x, y in zip(run.model.parameters(), other.model.parameters()):
                self.assertTrue(torch.equal(x, y))
