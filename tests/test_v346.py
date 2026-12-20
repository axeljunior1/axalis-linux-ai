import unittest
from src.axalis_ai.evaluation.v346 import measure, expected, DIALOGUE
from src.axalis_ai.evaluation.human346 import parse_questions
from src.axalis_ai.data.v346 import rows, shapes
from src.axalis_ai.data.v25.check import checked


class Contrasts(unittest.TestCase):
    def test_splits(self):
        a,b = rows("extra"),rows("test")
        self.assertEqual((len(a),len(b)),(240,180))
        self.assertFalse(shapes(a)&shapes(b))
        for data in (a,b):
            self.assertEqual(len({r["id"] for r in data}),len(data))
            for r in data:
                if r["kind"]=="command":
                    self.assertEqual(checked(r),r["command"])

    def test_pairs(self):
        data = rows("test")
        lines = list(map(expected,data))
        counts = measure(data,lines,True)
        self.assertEqual((counts["contrast"],counts["mixed"]),(30,60))
        self.assertEqual((counts["command"],counts["decline"]),(120,60))
        lines[0] = DIALOGUE["decline"]
        lines[61] = lines[60]
        counts = measure(data,lines,True)
        self.assertEqual((counts["contrast"],counts["mixed"]),(29,59))
        self.assertEqual((counts["false_decline"],counts["command_on_decline"]),(1,1))

    def test_missing(self):
        with self.assertRaises(ValueError):
            measure(rows("test"),[],True)

    def test_private_input(self):
        good = '{"kind":"command","instruction":"Lis a.txt","command":"cat -- a.txt"}'
        self.assertEqual(len(parse_questions(good)),1)
        for text in ("", "{}", good+"\n"+good, '{"kind":"command","instruction":"Lis"}'):
            with self.assertRaises(ValueError):
                parse_questions(text)
