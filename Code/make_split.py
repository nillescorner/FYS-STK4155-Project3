"""
Make a reproducible train/validation/test split
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]       #folder containing Code/ and data/
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REJ_DIR = DATA_DIR / "rejected"
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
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

    # 1) The data set is exactly the images in data/raw/<pattern>/.
    #    The folder an image is in decides its class.
    rows = []
    for folder in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        for img in sorted(folder.iterdir()):
            if img.name.startswith(".") or img.suffix.lower() not in IMAGE_EXT:
                continue
            rows.append({"pattern": folder.name, "name": img.name,
                         "file": f"data/raw/{folder.name}/{img.name}"})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No images found in {RAW_DIR}/<pattern>/")

    # 2) metadata.csv is only used to look up the knitter (username) of each
    #    photo, matched on the file name. Paths written on Windows use
    #    backslashes, so split on both / and \.
    meta = pd.read_csv(META)
    meta["name"] = [str(f).replace(chr(92), "/").split("/")[-1] for f in meta["file"]]
    # Match on (pattern, file name) first; fall back to the file name alone
    # for photos that were moved to another pattern folder.
    by_both = meta.drop_duplicates(["pattern", "name"]).set_index(["pattern", "name"])
    by_name = meta.drop_duplicates("name").set_index("name")
    keys = pd.MultiIndex.from_frame(df[["pattern", "name"]])
    exact = keys.isin(by_both.index)
    df["username"] = df["name"].map(by_name["username"])
    df["metadata_pattern"] = df["name"].map(by_name["pattern"])
    df.loc[exact, "username"] = by_both.loc[keys[exact], "username"].to_numpy()
    df.loc[exact, "metadata_pattern"] = df.loc[exact, "pattern"]
    meta = by_name
    # File names are <project_id>_<photo_id>.jpg
    df["project_id"] = df["name"].str.split("_").str[0]

    # Photos without a username each form their own group, so they are
    # still kept apart by project.
    missing = df["username"].isna() | (df["username"].astype(str) == "")
    df["username"] = df["username"].astype(object)
    df.loc[missing, "username"] = "anon_" + df.loc[missing, "project_id"]
    moved = df["metadata_pattern"].notna() & (df["metadata_pattern"] != df["pattern"])

    n_rejected = {}
    if REJ_DIR.exists():
        rej = {p.name for p in REJ_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXT}
        rej_meta = meta[meta.index.isin(rej)]
        n_rejected = rej_meta.groupby("pattern").size().to_dict()

    print("Images per class in data/raw (used as the data set):")
    print(f"  {'pattern':<28}{'images':>7}{'rejected':>10}{'no username':>13}"
          f"{'moved here':>12}")
    for c, g in df.groupby("pattern"):
        print(f"  {c:<28}{len(g):>7}{n_rejected.get(c, 0):>10}"
              f"{int(missing[g.index].sum()):>13}{int(moved[g.index].sum()):>12}")
    print("  ('no username': not found in metadata.csv, grouped by project instead;"
          "\n   'moved here': metadata.csv lists the photo under another pattern)")
    df = df.drop(columns=["name", "metadata_pattern"])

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
