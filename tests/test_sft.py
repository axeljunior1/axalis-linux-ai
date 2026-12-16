import unittest
from src.axalis_ai.training.sft import pairs, BPE, EOS, rows
from src.axalis_ai.training.train import batch
from src.axalis_ai.inference.chat import respond


class TestSFT(unittest.TestCase):
    def test_mask(self):
        tok = BPE.load()
        items = pairs(tok, "train")
        x, y = batch(items)
        for i, ((ids, start), row) in enumerate(zip(items, rows("train"))):
            self.assertTrue((y[i, :start-1] == -100).all())
            self.assertEqual(y[i, start-1:len(ids)-1].tolist(),
                             tok.encode(row["response"])+[EOS])
            self.assertTrue((y[i, len(ids)-1:] == -100).all())
            self.assertEqual(x[i, :start].tolist(), tok.prompt(row["instruction"]))

    def test_invalid_question(self):
        self.assertIn("Précise", respond(None, None, "  "))
        self.assertIn("longue", respond(None, None, "z"*1025))
