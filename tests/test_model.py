import unittest
import torch
from src.axalis_ai.model.gpt import GPT, config


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.model = GPT(config("micro"))

    def test_causal(self):
        x = torch.tensor([[1, 2, 3, 4], [1, 2, 9, 8]])
        logits = self.model(x)
        self.assertEqual(logits.shape, (2, 4, 507))
        torch.testing.assert_close(logits[0, :2], logits[1, :2])
        self.assertFalse(torch.equal(logits[0, 2:], logits[1, 2:]))

    def test_gradient_and_tie(self):
        self.assertIs(self.model.tokens.weight, self.model.head.weight)
        self.model(torch.tensor([[1, 3, 42]])).square().mean().backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(self.model.blocks[0].qkv.weight.grad.norm().item(), 0)

    def test_generation(self):
        prompt = [1, 3, 44]
        tokens = self.model.generate(prompt, 4)
        self.assertEqual(tokens, self.model.generate(prompt, 4))
        self.assertTrue(0 < len(tokens) <= 4)
        with self.assertRaises(ValueError):
            self.model.generate([1]*128)

    def test_full_context(self):
        model = GPT(config("v1"))
        with torch.no_grad():
            self.assertEqual(model(torch.ones((1, 256), dtype=torch.long)).shape, (1, 256, 507))
        with self.assertRaises(ValueError):
            model(torch.ones((1, 257), dtype=torch.long))
