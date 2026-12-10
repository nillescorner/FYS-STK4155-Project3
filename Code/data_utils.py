"""
Loading the sweater photos and turning them into arrays and features
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.preprocessing import StandardScaler


#Paths and global setting
ROOT = Path(__file__).resolve().parents[1]      #project root
DATA_DIR = ROOT / "data"
SPLIT_FILE = DATA_DIR / "split.csv"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = RESULTS_DIR / "figures"
PRED_DIR = RESULTS_DIR / "predictions"
TABLE_DIR = RESULTS_DIR / "tables"

SEED = 2026


def make_dirs():
    """
    Create the results folder if it doesnt exist
    """
    for d in (CACHE_DIR, FIG_DIR, PRED_DIR, TABLE_DIR):
        d.mkdir(parents = True, exist_ok = True)


def load_split(path = SPLIT_FILE):
    """
    Read split.csv naje by make_split.py
    
    Returns: 
    df: DataFrame with one row per image and columns including "pattern:, "file", "split" and an integer "label" 
    class_names: list of pattern names, sorted alphabetically, so that label k always means class_names[k] in every notebook
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run make_split.py from the project root first "
            "(python Code/make_split.py), so that it writes data/split.csv.")
    df = pd.read_csv(path)
    class_names = sorted(df["pattern"].unique())
    df["label"] = df["pattern"].map({c: i for i, c in enumerate(class_names)})
    return df, class_names


def _resolve(file): 
    """
    Path in split.csv are relative to the project root
    """
    p = Path(file)
    return p if p.is_absolute() else ROOT / p


def load_image(path, size, grayscale = False, crop = "center"):
    """
    Open one photo and return it as a uint8 array of shape (size, size, C)
    
    crop = "center": cut the largest centered square, the resize. This keeps most of sweater in frame
    crop = "pad": keep the whole photo annd pad it to a square with grey
    """

    img = Image.open(path)
    img = ImageOps.exif_transpose(img)            #respect phone rotation
    img = img.convert("L" if grayscale else "RGB")
    if crop == "center":
        img = ImageOps.fit(img, (size, size), method=Image.BILINEAR)
    elif crop == "pad":
        img = ImageOps.pad(img, (size, size), method=Image.BILINEAR,
                           color=128 if grayscale else (128, 128, 128))
    else:
        raise ValueError("crop must be 'center' or 'pad'")
    arr = np.asarray(img, dtype=np.uint8)
    return arr[..., None] if grayscale else arr


def load_images(split, size = 64, grayscale = False, crop = "center", cache = True, df = None):
    """
    All images of one split ('train', 'val' or 'test') as array
    
    Returns: 
    X: uint8 arrat, shape (n, size, size, 3) or (n, size, size, 1)
    y: int array, shape (n, ), labels 0 ... n_classes - 1

    The first call reads the JPEGs and stores the result in data/cache, later calls with same setting load the cache in about a second
    The cache is rebuilt automatically if split.csv is changed
    """

    if df is None:
        df, _ = load_split()
    rows = df[df["split"] == split]
    if len(rows) == 0:
        raise ValueError(f"No images with split == '{split}'")
    files = np.array(rows["file"].astype(str).tolist(), dtype=str)

    tag = f"{split}_{size}px_{'gray' if grayscale else 'rgb'}_{crop}"
    cache_file = CACHE_DIR / f"{tag}.npz"
    if cache and cache_file.exists():
        c = np.load(cache_file, allow_pickle=False)
        if np.array_equal(c["files"], files):
            return c["X"], c["y"]
        print(f"split.csv has changed since {cache_file.name} was made; rebuilding")

    X = np.empty((len(files), size, size, 1 if grayscale else 3), dtype=np.uint8)
    for i, f in enumerate(files):
        X[i] = load_image(_resolve(f), size, grayscale=grayscale, crop=crop)
        if (i + 1) % 500 == 0:
            print(f"  {split}: {i + 1}/{len(files)} images loaded")
    y = rows["label"].to_numpy().astype(np.int64)

    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, X=X, y=y, files=files)
    return X, y


def flatten_and_scale(X_train, *X_others):
    """
    Flatten images to vectors and standarside each pixel
    
    The scaler is fitted on the training data only and then applied to the other sets, so no information from test/val is leaked through
    
    Returns: (scaler, X_train_scaled, X_other1_scaled, ...)
    """

    def flat(X):
        return X.reshape(len(X), -1).astype(np.float32) / 255.0

    scaler = StandardScaler().fit(flat(X_train))
    out = [scaler.transform(flat(X_train))]
    out += [scaler.transform(flat(X)) for X in X_others]
    return (scaler, *out)


def color_histograms(X, bins):
    """
    Joint RGB colour histogram per image, normalised to one
    
    Gives bins**3 features (512 for bins = 8)
    """

    if X.shape[-1] != 3:
        raise ValueError("color_histograms needs RGB images")
    q = (X.astype(np.int32) * bins) // 256                 # 0 .. bins-1
    idx = (q[..., 0] * bins + q[..., 1]) * bins + q[..., 2]
    idx = idx.reshape(len(X), -1)
    H = np.zeros((len(X), bins ** 3), dtype=np.float32)
    for i in range(len(X)):
        H[i] = np.bincount(idx[i], minlength=bins ** 3)
    return H / H.sum(axis=1, keepdims=True)


def hog_features(X, pixels_per_cell = 8, cells_per_block = 2, orientations = 9):
    """
    Histogram of orientation gradients (HOG): describes edges and texture, such as cables, ribbing and colourwork, independently of yarn color

    Needs scikit-image
    """

    from skimage.feature import hog
    gray = X.mean(axis=-1) if X.shape[-1] == 3 else X[..., 0]
    return np.stack([
        hog(img, orientations=orientations,
            pixels_per_cell=(pixels_per_cell, pixels_per_cell),
            cells_per_block=(cells_per_block, cells_per_block),
            feature_vector=True)
        for img in gray
    ]).astype(np.float32)


def split_files(split, df = None):
    """
    Image paths of one split, in the same order as load_images returns them
    Pass to save_predictions(test_files = ...) to show misclassification
    """

    if df is None:
        df, _ = load_split()
    return df.loc[df["split"] == split, "file"].astype(str).tolist()


def class_counts(df):
    """
    Returns number of images per class and split
    """

    return pd.crosstab(df["pattern"], df["split"], margins=True)


def image_sizes(df):
    """
    Original width and height of every photo (before cropping), read from the
    file header without loading the pixels. Photos rotated by the phone
    (EXIF orientation 5-8) get width and height swapped, as they are shown

    Returns df with extra columns width, height and aspect (= height / width)
    """

    widths, heights = [], []
    for f in df["file"]:
        with Image.open(_resolve(f)) as img:
            w, h = img.size
            if img.getexif().get(274, 1) in (5, 6, 7, 8):
                w, h = h, w
        widths.append(w)
        heights.append(h)
    out = df.copy()
    out["width"], out["height"] = widths, heights
    out["aspect"] = out["height"] / out["width"]
    return out



def rejected_counts():
    """
    Number of photos per pattern that were moved to data/rejected/ during the
    manual cleaning. The pattern of a rejected photo is looked up in
    metadata.csv by its file name (or taken from its folder name if the
    rejected photos are sorted into pattern folders)
    """

    rej_dir = DATA_DIR / "rejected"
    files = [p for p in rej_dir.rglob("*")
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"}] if rej_dir.exists() else []
    meta_file = DATA_DIR / "metadata.csv"
    lookup = {}
    if meta_file.exists():
        meta = pd.read_csv(meta_file)
        names = [str(f).replace(chr(92), "/").split("/")[-1] for f in meta["file"]]
        lookup = dict(zip(names, meta["pattern"]))
    # The classes are the folders in data/raw. A folder in data/rejected such
    # as "marseille-rejected" belongs to the class whose name starts with
    # "marseille".
    classes = sorted(p.name for p in (DATA_DIR / "raw").iterdir() if p.is_dir())

    def from_folder(folder):
        base = folder.lower()
        for suffix in ("-rejected", "_rejected", " rejected", "-rejects"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
        matches = [c for c in classes if c.lower() == base or c.lower().startswith(base)]
        return matches[0] if len(matches) == 1 else None

    patterns = []
    for p in files:
        pattern = lookup.get(p.name)
        if pattern not in classes and p.parent != rej_dir:
            pattern = from_folder(p.parent.name) or pattern
        patterns.append(pattern if pattern is not None else "unknown")
    return pd.Series(patterns, dtype=object).value_counts().rename("rejected")



def hog_layout(size=64, pixels_per_cell=8, cells_per_block=2, orientations=9):
    """
    Where each HOG feature comes from, in the order hog_features returns them:
    block row, block column and edge direction (orientation bin) of every
    feature. Used to turn feature importances back into a map of the image
    """

    n_blocks = size // pixels_per_cell - cells_per_block + 1
    shape = (n_blocks, n_blocks, cells_per_block, cells_per_block, orientations)
    row, col, _, _, orient = np.indices(shape)
    return {"row": row.ravel(), "col": col.ravel(), "orientation": orient.ravel(),
            "n_blocks": n_blocks, "orientations": orientations}



def raw_features(X):
    """
    Pixels as a flat vector scaled to [0, 1], without standardisation
    (trees only compare values within one feature, so scaling does not matter)
    """

    return X.reshape(len(X), -1).astype(np.float32) / 255.0



def image_hashes(X, hash_size=16):
    """
    Perceptual "average hash" of each image: shrink to hash_size x hash_size
    grey pixels and mark each pixel as brighter or darker than the mean.
    Near-identical photos (same photo re-uploaded, resized or recompressed)
    get almost the same bits

    Returns: bool array, shape (n, hash_size**2)
    """

    gray = X.astype(np.float32).mean(axis=-1)
    n, h, w = gray.shape
    f = h // hash_size
    small = gray[:, :f * hash_size, :f * hash_size] \
        .reshape(n, hash_size, f, hash_size, f).mean(axis=(2, 4))
    return (small > small.mean(axis=(1, 2), keepdims=True)).reshape(n, -1)


def nearest_hash_match(hash_a, hash_b, chunk=64):
    """
    For each image in a: the image in b with the most similar hash.

    Returns: (index in b, fraction of differing bits) for every image in a;
    0 means identical hashes
    """

    best_idx = np.empty(len(hash_a), dtype=int)
    best_dist = np.empty(len(hash_a))
    B = hash_b.astype(np.uint8)
    for s in range(0, len(hash_a), chunk):
        A = hash_a[s:s + chunk].astype(np.uint8)
        # differing bits = |a| + |b| - 2 a.b
        d = A.sum(1)[:, None] + B.sum(1)[None, :] - 2 * A @ B.T
        best_idx[s:s + chunk] = d.argmin(axis=1)
        best_dist[s:s + chunk] = d.min(axis=1) / hash_a.shape[1]
    return best_idx, best_dist
