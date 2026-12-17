import unittest
import torch

from src.axalis_ai.model.copy34 import Decoder
from src.axalis_ai.inference.cached34 import generate
from src.axalis_ai.training.v34 import pack
from src.axalis_ai.data.v34 import read,tokenizer


class TestsV34(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        tok = tokenizer()
        self.prompts = [tok.prompt("Où suis-je ?"),tok.prompt("Lis tout « rue d'été.txt » maintenant.")]

    def test_decoding(self):
        for mode in ("plain","copy"):
            model = Decoder(mode).eval()
            self.assertEqual(model.decode(self.prompts,12),generate(model,self.prompts,12))

    def test_loss(self):
        for mode in ("plain","copy"):
            model = Decoder(mode)
            x,p,y = pack([(q+[50,61,2],len(q)) for q in self.prompts])
            z = model(x,p)
            self.assertTrue(torch.isfinite(z[:,:,5:]).all())
            self.assertTrue(torch.allclose(z.exp().sum(-1),torch.ones_like(y,dtype=torch.float)))
            loss = torch.nn.functional.nll_loss(z.flatten(0,1),y.flatten())
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_no_future(self):
        m = Decoder("copy").eval()
        q = self.prompts[1]
        x = torch.tensor([q+[70,71,72],q+[102,53,60]])
        a,b = m(x,torch.tensor([[len(q)-1]]*2))
        torch.testing.assert_close(a,b)

    def test_development(self):
        self.assertEqual(len(read("train")),20000)
        self.assertEqual(len(read("validation")),420)
