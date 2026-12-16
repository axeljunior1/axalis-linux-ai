import unittest
from src.axalis_ai.tokenizer.bpe import BPE, DATA, SPECIAL, rows


class TestBPE(unittest.TestCase):
    def test_roundtrip(self):
        tok = BPE.load()
        for text in ["", "  ÉTÉ\t\r\n", "ls -A -- '~/mon été' 🚲", "<EOS>", "e\u0301"]:
            ids = tok.encode(text)
            self.assertTrue(all(i >= len(SPECIAL) for i in ids))
            self.assertEqual(tok.decode(ids), text)
        self.assertEqual(b"".join(tok.table[5:261]), bytes(range(256)))

    def test_train_only(self):
        raw = (DATA/"train/pretrain.txt").read_text(encoding="utf-8")
        self.assertEqual(BPE.fit(raw).pairs, BPE.load().pairs)

    def test_all_dialogues(self):
        tok = BPE.load()
        for split in ("train", "validation", "test"):
            for row in rows(split):
                for key in ("instruction", "response"):
                    text = row[key]
                    self.assertEqual(tok.decode(tok.encode(text)), text)
