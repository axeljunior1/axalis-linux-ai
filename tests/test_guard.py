import unittest
from unittest.mock import patch
from src.axalis_ai.validation.guard import verified, REFUSAL
from src.axalis_ai.inference.chat import respond
from src.axalis_ai.tokenizer.bpe import BPE, rows


class TestGuard(unittest.TestCase):
    def test_strict(self):
        item = rows("train")[0]
        self.assertTrue(verified(item["instruction"], item["response"]))
        self.assertFalse(verified(item["instruction"], item["response"]+"; echo x"))
        self.assertFalse(verified("Autre demande", item["response"]))

    def test_no_test_reference(self):
        for row in rows("test"):
            self.assertFalse(verified(row["instruction"], row["response"]))

    def test_cli_abstains(self):
        tok = BPE.load()
        with patch("src.axalis_ai.model.gpt.GPT") as model:
            model.cfg = {"context_length": 256}
            model.generate.return_value = tok.encode("texte incertain")
            self.assertEqual(respond(model, tok, "Question"), REFUSAL)
