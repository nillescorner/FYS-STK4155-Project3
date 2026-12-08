"""
Make a reproducible train/validation/test split, grouped by Ravelry user.

Usage:  python make_split.py            -> data/split.csv
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]       #folder containing Code/ and data/
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
META = DATA_DIR / "metadata.csv"
OUT = DATA_DIR / "split.csv"


def grouped_holdout(df, n_splits, seed):
    """Split off ~1/n_splits of df, stratified by class and grouped by user."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, hold_idx = next(sgkf.split(df, df["pattern"], groups=df["username"]))
    return df.iloc[rest_idx], df.iloc[hold_idx]


def main():
    if not META.exists():
        raise SystemExit(f"Cannot find {META}. It should be directly in the data folder.")
    if not RAW_DIR.exists():
        raise SystemExit(f"Cannot find {RAW_DIR}. The photos should be in "
                         "data/raw/<pattern name>/.")

    df = pd.read_csv(META)
    n0 = df.groupby("pattern").size()

    # Rebuild every path as data/raw/<pattern>/<file name> relative to the root.
    # Paths written on Windows use backslashes, so split on both / and \.
    df["file"] = [f"data/raw/{p}/{str(f).replace(chr(92), '/').split('/')[-1]}"
                  for p, f in zip(df["pattern"], df["file"])]
    exists = df["file"].map(lambda f: (ROOT / f).exists())

    if not exists.any():
        example = ROOT / df["file"].iloc[0]
        folders = sorted(p.name for p in RAW_DIR.iterdir() if p.is_dir())
        some = sorted(p.name for p in RAW_DIR.rglob("*.jp*g"))[:3]
        raise SystemExit(
            "None of the images in metadata.csv were found.\n"
            f"  Looked for e.g.: {example}\n"
            f"  Folders in data/raw: {folders}\n"
            f"  Example image files found: {some}\n"
            "Check that the folder names match the 'pattern' column in "
            "metadata.csv and that the photos are inside them.")

    df = df[exists].reset_index(drop=True)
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
