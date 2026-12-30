"""Shared input data, random seeds and evaluation for the four experiments."""

import random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def set_seed(seed=42, *, use_torch=True):
    """Seed Python, NumPy and optionally PyTorch before constructing models."""
    random.seed(seed)
    np.random.seed(seed)
    if use_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def prepare_mnli(frame):
    """Discard unannotated pairs and map MNLI contradiction (2) to binary 1."""
    data = frame.loc[frame.label != -1, ["premise", "hypothesis", "label"]].copy()
    data["label"] = data.label.eq(2).astype(int)
    return data.reset_index(drop=True)


def load_splits(custom_path, *, include_train=False):
    """Load public MNLI splits and the untouched binary test CSV.

    The mismatched validation split serves as a public evaluation set.
    Only the logistic regression baseline needs the MNLI training split.
    """
    from datasets import load_dataset

    custom = pd.read_csv(Path(custom_path))[["premise", "hypothesis", "label"]]
    if custom.empty or custom.isna().any().any() or not custom.label.isin([0, 1]).all():
        raise ValueError("Expected complete text pairs with binary labels")
    names = {"train": "train"} if include_train else {}
    names.update(val="validation_matched", test="validation_mismatched")
    splits = {}
    for key, name in names.items():
        raw = load_dataset("nyu-mll/multi_nli", split=name)
        splits[key] = prepare_mnli(
            raw.select_columns(["premise", "hypothesis", "label"]).to_pandas()
        )
    splits["custom"] = custom
    return splits


def evaluate(y_true, y_pred):
    """Report binary metrics with contradiction as the positive class."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def calculate_metrics(y_true, probs, threshold=0.5):
    """Threshold contradiction probabilities before scoring."""
    return evaluate(y_true, (probs >= threshold).astype(int))


def baseline_results(splits, predictions):
    """Score each baseline split in its original row order."""
    names = {
        "train": "Train",
        "val": "MNLI matched",
        "test": "MNLI mismatched",
        "custom": "Custom test",
    }
    return pd.DataFrame(
        {names[k]: evaluate(df.label, predictions[k]) for k, df in splits.items()}
    ).T
