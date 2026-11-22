"""
Move downloaded photos that show a person's face out of the dataset.

LLM-assisted (Claude): adapt this tag to the format required by the course's
LLM usage guidelines, and make sure you have tested and understood it.

Uses OpenCV's built-in Haar cascade face detectors (frontal + profile), so no
model download is needed. Flagged images are MOVED (not deleted) from
data/raw/<pattern>/ to data/rejected/faces/<pattern>/, which make_split.py
then drops automatically. Every flagged file is also listed in
data/face_flags.csv so you can report how many were removed.

The detector is not perfect: it misses some faces (side views, sunglasses,
hair over the face) and sometimes flags knit textures as faces. Skim
data/rejected/faces/ afterwards and move false alarms back by hand, and skim
data/raw/ for faces it missed.

Usage
-----
  pip install "opencv-python<5"   (OpenCV 5 no longer ships the face models)

  # See what would be flagged, without moving anything
  python filter_faces.py --dry-run

  # Move the flagged images
  python filter_faces.py

Options
  --min-size 0.06   smallest face to count, as a fraction of the shorter image
                    side (raise it to ignore tiny faces in the background)
  --neighbors 6     detector strictness; higher = fewer false alarms but
                    more missed faces
"""

import argparse
import csv
import shutil
from pathlib import Path

import cv2

RAW_DIR = Path("data/raw")
REJECT_DIR = Path("data/rejected/faces")
LOG_FILE = Path("data/face_flags.csv")
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_detectors():
    base = Path(cv2.data.haarcascades)
    detectors = []
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        det = cv2.CascadeClassifier(str(base / name))
        if det.empty():
            raise RuntimeError(f"Could not load {name} from {base}. "
                               "Install OpenCV 4: pip install \"opencv-python<5\"")
        detectors.append(det)
    return detectors


def count_faces(path, detectors, min_frac, neighbors):
    """Number of faces found in the image (0 if it can't be read)."""
    img = cv2.imread(str(path))
    if img is None:
        return 0
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    side = int(min(gray.shape) * min_frac)
    n = 0
    for det in detectors:
        # The profile detector only finds faces turned one way, so also run
        # each detector on the mirrored image.
        for g in (gray, cv2.flip(gray, 1)):
            faces = det.detectMultiScale(g, scaleFactor=1.1, minNeighbors=neighbors,
                                         minSize=(side, side))
            n += len(faces)
        if n:
            break
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="only list flagged images, don't move them")
    ap.add_argument("--min-size", type=float, default=0.06)
    ap.add_argument("--neighbors", type=int, default=6)
    args = ap.parse_args()

    detectors = load_detectors()
    files = sorted(p for p in RAW_DIR.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not files:
        raise SystemExit(f"No images found under {RAW_DIR}/ - run the download first.")

    flagged, per_class = [], {}
    for i, path in enumerate(files, 1):
        pattern = path.parent.name
        total, hits = per_class.get(pattern, (0, 0))
        n = count_faces(path, detectors, args.min_size, args.neighbors)
        if n:
            flagged.append({"pattern": pattern, "file": str(path), "faces": n})
            hits += 1
            if not args.dry_run:
                dest = REJECT_DIR / pattern / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(dest))
        per_class[pattern] = (total + 1, hits)
        if i % 200 == 0:
            print(f"  checked {i}/{len(files)} images, {len(flagged)} with faces")

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pattern", "file", "faces"])
        w.writeheader()
        w.writerows(flagged)

    verb = "would move" if args.dry_run else "moved"
    print(f"\nImages with faces per class ({verb} to {REJECT_DIR}/):")
    for pattern, (total, hits) in sorted(per_class.items()):
        print(f"  {pattern:<30} {hits:>5} of {total:>5}  ({hits / total:.0%})")
    print(f"\n{len(flagged)} of {len(files)} images flagged; list in {LOG_FILE}")


if __name__ == "__main__":
    main()
