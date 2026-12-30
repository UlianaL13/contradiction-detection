"""Review generated pairs without showing the generator's label."""
from pathlib import Path

import pandas as pd


def annotate(path, read=input):
    """Resume manual review and save each answer immediately.

    Parameters
    ----------
    path : str | Path
        CSV with premise, hypothesis and my_label columns. Existing labels
        are skipped. The file is updated in place.
    read : callable, default input
        Prompt for 0 (no contradiction), 1 (contradiction), 2 (ambiguous)
        or q (pause). Ambiguous answers are stored as -1.

    Returns
    -------
    None
        Quitting leaves the current pair unlabeled for the next session.
    """
    path = Path(path)
    if not path.exists():
        print("No new pairs to annotate")
        return

    try:
        from IPython.display import clear_output
    except ImportError:
        clear_output = None

    df = pd.read_csv(path, dtype={"source_id": str})
    for i in df.index:
        if pd.notna(df.at[i, "my_label"]):
            continue

        if clear_output is not None and read is input:
            clear_output(wait=True)

        print(f"Example {i + 1}/{len(df)}")
        print(f"Annotated: {df['my_label'].notna().sum()}")
        print("=" * 80)
        print("\nPREMISE:")
        print(df.at[i, "premise"])
        print("\nHYPOTHESIS:")
        print(df.at[i, "hypothesis"])
        print("\n" + "=" * 80)
        print("0 — No contradiction")
        print("1 — Contradiction")
        print("2 — Ambiguous")
        print("q — Quit")

        while True:
            answer = read("Label: ").strip()
            if answer in {"0", "1", "2", "q"}:
                break

        if answer == "q":
            break

        df.at[i, "my_label"] = -1 if answer == "2" else int(answer)
        df.to_csv(path, index=False)

    print("Progress saved!")
