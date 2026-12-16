import unittest
from collections import Counter
from src.axalis_ai.data.v2 import generate, EXPLAIN


class TestCorpusV2(unittest.TestCase):
    def test_examples(self):
        rows = list(generate())
        self.assertEqual(len(set(r["instruction"] for r in rows)), 600)
        self.assertEqual(Counter(r.get("intent",r["kind"]) for r in rows),
                         Counter({k:40 for k in EXPLAIN} | {"clarify":60,"decline":60}))
        for r in rows:
            if "command" in r:
                self.assertEqual(r["response"],r["command"]+"\n"+r["explanation"])
            else:
                self.assertNotIn("\n",r["response"])
        self.assertEqual(rows[0]["command"],"tail -n 7 -- 'suivi été.log'")
        self.assertEqual(rows[0]["args"]["n"],7)
