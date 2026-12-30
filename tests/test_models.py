"""Small offline regression tests. No MNLI download or model weights needed."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.experiment import prepare_mnli, set_seed
from src.fusion import (
    AdaptiveBidirectionalModel,
    build_features,
    load_features,
    search_alpha,
)
from src.logistic import fit_logistic, predict_logistic


class ModelTests(unittest.TestCase):
    def test_binary_labels(self):
        frame = pd.DataFrame(
            dict(
                premise=["a cat"] * 4,
                hypothesis=["one", "two", "three", "four"],
                label=[-1, 0, 1, 2],
            )
        )
        data = prepare_mnli(frame)
        self.assertEqual(data.label.tolist(), [0, 0, 1])
        vec, model = fit_logistic(data)
        preds, probs = predict_logistic({"train": data}, vec, model)
        self.assertEqual(len(preds["train"]), 3)
        self.assertTrue(np.all((probs["train"] >= 0) & (probs["train"] <= 1)))

    def test_symmetry(self):
        set_seed(42)
        model = AdaptiveBidirectionalModel().eval()
        f, b = build_features(np.array([[0.7, 0.1, 0.2]]), np.array([[0.2, 0.3, 0.5]]))
        x, y = map(torch.from_numpy, (f, b))
        p, w = model(x, y)
        q, v = model(y, x)
        torch.testing.assert_close(p, q)
        torch.testing.assert_close(w, v.flip(1))

    def test_groups_and_seed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.npz"
            groups = np.repeat(np.arange(20), 2)
            scores = np.column_stack([groups / 20, 1 - groups / 20, groups * 0])
            data = {"val_groups": groups}
            for k in ("val", "test", "custom"):
                data[k + "_forward"] = scores
                data[k + "_backward"] = scores
                data[k + "_labels"] = groups % 2
            np.savez(path, **data)
            first = load_features(path, 42)
            second = load_features(path, 42)
            np.testing.assert_array_equal(first["train"][0], second["train"][0])
            self.assertFalse(
                set(first["train"][0][:, 0]) & set(first["valid"][0][:, 0])
            )
            np.testing.assert_array_equal(first["custom"][2], groups % 2)

    def test_grid(self):
        f = np.array([[0.9], [0.1]])
        alpha, grid, scores = search_alpha(f, 1 - f, np.array([1, 0]))
        self.assertEqual(len(grid), 101)
        self.assertGreater(alpha, 0.5)
        self.assertEqual(max(scores), 1)
