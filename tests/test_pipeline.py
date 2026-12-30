import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from src.annotation import annotate
from src.extraction import collect, is_valid_sentence
from src.generation import create_pairs, extract_json


class PipelineTests(unittest.TestCase):
    def test_sentences(self):
        sentence = "The museum opened in early June."
        self.assertFalse(is_valid_sentence("It opened in early June."))
        doc = SimpleNamespace(sents=[SimpleNamespace(text=sentence)] * 3)
        articles = [dict(id=i, title="Museum", text=sentence) for i in range(2)]
        df = collect(articles, 2, nlp=Mock(return_value=doc))
        self.assertEqual(df.premise.tolist(), [sentence])

    def test_generation_and_resume(self):
        response = dict(applicable=True, easy_contradiction="A.", hard_negative="B.")
        self.assertIsNone(extract_json("invalid"))
        with TemporaryDirectory() as folder:
            review = Path(folder) / "review.csv"
            output = Path(folder) / "pairs.csv"
            review.write_text("source_id,title,premise,approved\n1,Museum,Premise.,1\n")
            with patch("src.generation.load_model", return_value=(None, None)), \
                 patch("src.generation.generate_response", return_value=json.dumps(response)):
                pairs = create_pairs(review, output)
                self.assertEqual(pairs.label.tolist(), [1, 0])
                with self.assertRaises(FileExistsError):
                    create_pairs(review, output)
            annotate(output, read=Mock(side_effect=["1", "q"]))
            annotate(output, read=Mock(side_effect=["0"]))
            self.assertEqual(pd.read_csv(output).my_label.tolist(), [1, 0])
