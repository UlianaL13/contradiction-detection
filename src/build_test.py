"""Build the held-out test set from a frozen annotation table."""
from pathlib import Path
import argparse

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def build_test(df):
    """Keep matching binary labels and remove duplicate rows in their original order.

    Parameters
    ----------
    df : pd.DataFrame
        Table with premise, hypothesis, my_label and second_label columns.

    Returns
    -------
    pd.DataFrame
        Unique pairs with premise, hypothesis and integer label columns.

    Raises
    ------
    ValueError
        If a retained text is missing or blank, or a pair has conflicting labels.
    """
    manual = pd.to_numeric(df["my_label"])
    second = pd.to_numeric(df["second_label"])
    keep = manual.isin([0, 1]) & manual.eq(second)
    keys = ["premise", "hypothesis"]
    result = df.loc[keep, keys].copy()
    result["label"] = manual.loc[keep].astype(int)
    if result[keys].fillna("").apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Empty premise or hypothesis")
    result = result.drop_duplicates(ignore_index=True)
    if result.duplicated(keys).any():
        raise ValueError("Conflicting labels for the same pair")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "annotations.csv")
    parser.add_argument("--output", type=Path, default=DATA / "test_dataset.csv")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output file")
    test = build_test(pd.read_csv(args.input))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    test.to_csv(args.output, index=False, lineterminator="\n")
    print(len(test), "pairs", test.label.value_counts().to_dict())
