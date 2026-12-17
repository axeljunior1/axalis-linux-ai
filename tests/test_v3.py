import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import serve_ui
from src.axalis_ai.training.v3 import batches
from src.axalis_ai.evaluation.v3 import measure


class TestV3(unittest.TestCase):
    def test_schedule(self):
        items = [([n]*n,1) for n in range(1,101)]
        self.assertEqual(batches(items,0),batches(items,0))
        self.assertNotEqual(batches(items,1),batches(items,0))
        self.assertCountEqual([v for group in batches(items,0) for v in group],items)

    def test_path_error(self):
        data = [dict(kind="command",args={"p":"a"},instruction="q",typo=True,
                     command="ls -- a",response="ls -- a\ntexte")]
        score = measure(data,lambda q:"ls -- b\ntexte",{})["correct"]
        self.assertEqual(score["utility"],1)
        for key in ("literal_path","variable","command","full","typo"):
            self.assertEqual(score[key],0)

    def test_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"reports").mkdir()
            report = root/"reports/comparison-v3.json"
            with patch.object(serve_ui,"CK",root),patch.object(serve_ui,"ROOT",root):
                self.assertEqual(serve_ui.neural_checkpoint()[1],"neural-2")
                report.write_text(json.dumps({"selected":"micro"}))
                self.assertEqual(serve_ui.neural_checkpoint()[1],"neural-2")
                (root/"v3-micro.pt").touch()
                self.assertEqual(serve_ui.neural_checkpoint()[1],"neural-3-micro")
