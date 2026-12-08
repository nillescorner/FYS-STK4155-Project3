"""
Make a reproducible train/validation/test split, grouped by Ravelry user.

LLM-assisted (Claude): adapt this tag to the format required by the course's
LLM usage guidelines.

Grouping by user means that all photos of one project (and all projects by
the same knitter, who tends to photograph in the same room/light/mirror)
end up in the same split, so the test accuracy is not inflated by near-
duplicate photos. The split is also stratified so each class keeps roughly
the same proportion in all three parts.

Cleaning workflow: look through data/raw/<pattern>/ and MOVE bad images
(yarn close-ups, unfinished work, wrong garment, ...) into data/rejected/.
Rows whose file no longer exists are dropped here, and the number dropped
per class is printed so you can report it.

Usage:  python make_split.py            -> data/split.csv
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 2026
META = Path("data/metadata.csv")
OUT = Path("data/split.csv")


def grouped_holdout(df, n_splits, seed):
    """Split off ~1/n_splits of df, stratified by class and grouped by user."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, hold_idx = next(sgkf.split(df, df["pattern"], groups=df["username"]))
    return df.iloc[rest_idx], df.iloc[hold_idx]


def main():
    df = pd.read_csv(META)
    n0 = df.groupby("pattern").size()
    df = df[df["file"].map(lambda f: Path(f).exists())].reset_index(drop=True)
    # Missing usernames would otherwise all form one huge group.
    df["username"] = df["username"].fillna("").astype(str)
    blank = df["username"] == ""
    df.loc[blank, "username"] = "anon_" + df.loc[blank, "project_id"].astype(str)

    print("Images per class (downloaded -> kept after cleaning):")
    kept = df.groupby("pattern").size()
    for c in n0.index:
        print(f"  {c:<30} {n0[c]:>5} -> {kept.get(c, 0):>5}")

    trainval, test = grouped_holdout(df, n_splits=7, seed=SEED)        # ~14% test
    train, val = grouped_holdout(trainval, n_splits=6, seed=SEED + 1)  # ~14% val

    df["split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"

    # Sanity check: no user appears in more than one split.
    assert (df.groupby("username")["split"].nunique() == 1).all()

    df.to_csv(OUT, index=False)
    print("\nSplit sizes per class:")
    print(pd.crosstab(df["pattern"], df["split"], margins=True))
    print(f"\nWrote {OUT} (seed {SEED})")


if __name__ == "__main__":
    main()
