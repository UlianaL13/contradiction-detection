import unittest

import pandas as pd

from src.build_test import DATA, build_test


class DatasetTests(unittest.TestCase):
    def test_release(self):
        actual = build_test(pd.read_csv(DATA / "annotations.csv"))
        pd.testing.assert_frame_equal(actual, pd.read_csv(DATA / "test_dataset.csv"))
        self.assertEqual(list(actual), ["premise", "hypothesis", "label"])
        self.assertEqual(actual.label.value_counts().to_dict(), {0: 194, 1: 125})
        self.assertEqual(actual.premise.nunique(), 102)

    def test_filter(self):
        df = pd.DataFrame({
            "premise": ["A"] * 6, "hypothesis": list("BBCDEF"),
            "my_label": [1, 1, None, -1, 0, 2],
            "second_label": [1, 1, None, -1, 1, 2],
        })
        self.assertEqual(build_test(df).values.tolist(), [["A", "B", 1]])
        df.loc[0, ["my_label", "second_label"]] = 0
        with self.assertRaises(ValueError):
            build_test(df)
