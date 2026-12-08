"""
Download project photos for chosen PetiteKnit patterns from the Ravelry API.

LLM-assisted (Claude): adapt this tag to the exact format required by the
course's LLM usage guidelines, and make sure you have tested and understood it.

Setup
-----
1. Create a free Ravelry account and register an app at
   https://www.ravelry.com/pro/developer  (choose "Basic Auth - read only").
   Read and follow the API terms of use.
2. Put the credentials in environment variables (never commit them to git):
       export RAVELRY_USERNAME=read-xxxxxxxxxxxx
       export RAVELRY_KEY=xxxxxxxxxxxxxxxxxxxx
3. pip install requests

Usage
-----
  # 1) List PetiteKnit patterns with project counts -> patterns.csv
  python ravelry_download.py patterns

  # 2) Look at the raw JSON of one project-search result (check field names!)
  python ravelry_download.py probe --pattern-id 1234567

  # 3) Download photos for the patterns you picked
  python ravelry_download.py download --pattern-ids 1234567 2345678 3456789 \
         --max-projects 400

  Add --all-photos to fetch every photo of each project instead of only the
  first one (costs one extra API call per project, and gives several photos
  per project -> you MUST then split by project/user, see make_split.py).

  Re-running is safe: images already in data/raw/ are not downloaded again,
  and images you moved to data/rejected/ (e.g. by filter_faces.py) are skipped
  for good. To get MORE images, raise --max-projects (e.g. 400 -> 800): the
  first 400 projects are skipped and only the next 400 are downloaded.
  --max-projects counts rejected projects too, so to top up a pattern after
  rejecting N of its images, raise it by about N. Easier: use --add N to get
  exactly N new projects per pattern, e.g.
      python ravelry_download.py download --pattern-ids 1234567 --add 50
  You can run patterns separately: data/metadata.csv keeps the rows of
  patterns that are not in the current run. To DROP a pattern from the
  dataset, delete its rows from metadata.csv (or delete the file and re-run
  the download with only the patterns you want).

Output
------
  data/raw/<pattern-permalink>/<project_id>_<photo_id>.jpg
  data/metadata.csv   (one row per image)
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import requests

BASE_URL = "https://api.ravelry.com"
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
REJECT_DIR = DATA_DIR / "rejected"
META_FILE = DATA_DIR / "metadata.csv"

# Preferred photo sizes, largest first. Check these against `probe` output.
PHOTO_SIZE_KEYS = ["medium2_url", "medium_url", "small2_url", "small_url"]


# --------------------------------------------------------------------------
# API client
# --------------------------------------------------------------------------
class Ravelry:
    """Minimal read-only Ravelry API client with politeness delay and retries."""

    def __init__(self, username, key, delay=1.0):
        self.session = requests.Session()
        self.session.auth = (username, key)
        self.session.headers["User-Agent"] = "FYS-STK4155 student project (UiO)"
        self.delay = delay  # seconds between requests; be nice to the server

    def get(self, path, **params):
        params = {k: v for k, v in params.items() if v is not None}
        for attempt in range(5):
            time.sleep(self.delay)
            r = self.session.get(BASE_URL + path, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                wait = 5 * 2**attempt
                print(f"  HTTP {r.status_code} on {path}, retrying in {wait}s")
                time.sleep(wait)
                continue
            if r.status_code == 401:
                sys.exit("401 Unauthorized: check RAVELRY_USERNAME / RAVELRY_KEY.")
            r.raise_for_status()
        raise RuntimeError(f"Giving up on {path} after repeated errors")


def make_client(delay):
    user = os.environ.get("RAVELRY_USERNAME")
    key = os.environ.get("RAVELRY_KEY")
    if not user or not key:
        sys.exit("Set RAVELRY_USERNAME and RAVELRY_KEY environment variables first.")
    return Ravelry(user, key, delay=delay)


def page_count(response):
    return (response.get("paginator") or {}).get("page_count", 1)


# --------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------
def _norm(s):
    return (s or "").lower().replace(" ", "")


def search_designer_patterns(api, designer, max_pages=10):
    """Knitting patterns whose designer name matches `designer`.

    A text search for the designer name also matches many patterns by other
    designers, so we only look at the first `max_pages` pages (best matches
    first) and stop early once whole pages contain none of the designer's
    patterns.
    """
    found, page, empty_pages = {}, 1, 0
    while page <= max_pages:
        d = api.get("/patterns/search.json", query=designer, craft="knitting",
                    page=page, page_size=100)
        n_before = len(found)
        for p in d.get("patterns", []):
            des = (p.get("designer") or {}).get("name", "")
            if _norm(designer) in _norm(des):
                found[p["id"]] = {"id": p["id"], "name": p.get("name"),
                                  "permalink": p.get("permalink"), "designer": des}
        new = len(found) - n_before
        print(f"  page {page}/{page_count(d)}: {new} new {designer} patterns "
              f"({len(found)} total)")
        empty_pages = empty_pages + 1 if new == 0 else 0
        if page >= page_count(d) or empty_pages >= 2:
            break
        page += 1
    return list(found.values())


def get_pattern_details(api, ids):
    """Full pattern records (incl. projects_count) for a list of ids, in batches."""
    details = {}
    ids = list(ids)
    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        d = api.get("/patterns.json", ids=" ".join(str(x) for x in batch))
        pats = d.get("patterns", {})
        # The API returns a dict keyed by id; handle a list too, just in case.
        items = pats.values() if isinstance(pats, dict) else pats
        for p in items:
            details[p["id"]] = p
    return details


def cmd_patterns(args):
    api = make_client(args.delay)
    pats = search_designer_patterns(api, args.designer)
    print(f"Found {len(pats)} patterns by {args.designer}; fetching details...")
    details = get_pattern_details(api, [p["id"] for p in pats])
    for p in pats:
        det = details.get(p["id"], {})
        p["projects_count"] = det.get("projects_count")
        cats = det.get("pattern_categories") or []
        p["category"] = cats[0].get("name") if cats else ""
    pats.sort(key=lambda p: -(p["projects_count"] or 0))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "name", "permalink", "category",
                                          "projects_count", "designer"])
        w.writeheader()
        w.writerows(pats)
    print(f"Wrote {args.out}. Top 15 by number of projects:")
    for p in pats[:15]:
        print(f"  {p['id']:>8}  {p['projects_count']:>6}  {p['category']:<12} {p['name']}")


# --------------------------------------------------------------------------
# Projects and photos
# --------------------------------------------------------------------------
def best_photo_url(photo):
    for k in PHOTO_SIZE_KEYS:
        if photo.get(k):
            return photo[k]
    return None


def collect_projects(api, pattern, max_projects, extra_params, finished_only=True,
                     add=None, known_ids=frozenset()):
    """Projects made from `pattern` that have at least one photo.

    Searches projects by the pattern name and keeps only results whose
    pattern_id matches exactly, so similarly named patterns are filtered out.

    Normally stops after `max_projects` projects. With `add=N` it instead
    stops once it has found N projects whose id is not in `known_ids`
    (projects you already downloaded or rejected).
    """
    def done():
        if add is not None:
            return n_new >= add
        return len(out) >= max_projects

    out, page, n_new = [], 1, 0
    while not done():
        d = api.get("/projects/search.json", query=pattern["name"],
                    page=page, page_size=100, **extra_params)
        projects = d.get("projects", [])
        if not projects:
            break
        for pr in projects:
            if pr.get("pattern_id") != pattern["id"] or not pr.get("first_photo"):
                continue
            if finished_only and pr.get("status_name") != "Finished":
                continue
            out.append(pr)
            if str(pr["id"]) not in known_ids:
                n_new += 1
            if done():
                break
        if page >= page_count(d):
            break
        page += 1
    if add is not None and n_new < add:
        print(f"  Only {n_new} new projects available (asked for {add})")
    return out


def project_photos(api, project, all_photos):
    if not all_photos:
        return [project["first_photo"]]
    username = (project.get("user") or {}).get("username")
    if not username:
        return [project["first_photo"]]
    d = api.get(f"/projects/{username}/{project['id']}.json")
    photos = (d.get("project") or {}).get("photos") or []
    return photos or [project["first_photo"]]


def download(url, path):
    if path.exists():
        return True
    r = requests.get(url, timeout=30)  # photo CDN, no API auth needed
    if r.status_code != 200:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return True


def cmd_probe(args):
    api = make_client(args.delay)
    pat = get_pattern_details(api, [args.pattern_id])[args.pattern_id]
    print(f"Pattern: {pat['name']} (permalink {pat.get('permalink')}, "
          f"{pat.get('projects_count')} projects)")
    d = api.get("/projects/search.json", query=pat["name"], page_size=5)
    print(json.dumps(d.get("projects", [])[:1], indent=2)[:4000])
    print("paginator:", d.get("paginator"))


def cmd_download(args):
    api = make_client(args.delay)
    extra = dict(kv.split("=", 1) for kv in args.param)  # e.g. photo=yes
    details = get_pattern_details(api, args.pattern_ids)

    # Images you moved to data/rejected/ (any subfolder) are never fetched again.
    rejected = ({p.name for p in REJECT_DIR.rglob("*") if p.is_file()}
                if REJECT_DIR.exists() else set())
    if rejected:
        print(f"Skipping {len(rejected)} previously rejected images in {REJECT_DIR}/")
    rejected_projects = {name.split("_")[0] for name in rejected}

    rows = []
    for pid in args.pattern_ids:
        pat = details[pid]
        print(f"\n== {pat['name']} (id {pid}) ==")
        pat_dir = RAW_DIR / pat["permalink"]
        have_projects = ({p.name.split("_")[0] for p in pat_dir.glob("*.jpg")}
                         if pat_dir.exists() else set())
        projects = collect_projects(api, pat, args.max_projects, extra,
                                    finished_only=not args.include_unfinished,
                                    add=args.add,
                                    known_ids=have_projects | rejected_projects)
        print(f"  {len(projects)} projects with photos")
        n_new = n_have = n_rej = 0
        for i, pr in enumerate(projects, 1):
            username = (pr.get("user") or {}).get("username", "")
            for ph in project_photos(api, pr, args.all_photos):
                url = best_photo_url(ph)
                if not url:
                    continue
                path = RAW_DIR / pat["permalink"] / f"{pr['id']}_{ph.get('id')}.jpg"
                if path.name in rejected:
                    n_rej += 1
                    continue
                existed = path.exists()
                if download(url, path):
                    if existed:
                        n_have += 1
                    else:
                        n_new += 1
                    rows.append({"pattern_id": pid, "pattern": pat["permalink"],
                                 "project_id": pr["id"], "username": username,
                                 "photo_id": ph.get("id"), "url": url,
                                 "file": str(path)})
            if i % 50 == 0:
                print(f"  {i}/{len(projects)} projects done")
        print(f"  {n_new} new, {n_have} already downloaded, {n_rej} skipped (rejected)")

    # Merge with the existing metadata.csv instead of overwriting it:
    # - rows of patterns NOT in this run are kept as they are, so you can top
    #   up some patterns without losing the others;
    # - rows of patterns in this run are kept if their image is still in
    #   data/raw/ and this run didn't list it again (e.g. older downloads).
    kept = []
    if META_FILE.exists():
        this_run = {str(pid) for pid in args.pattern_ids}
        new_files = {r["file"] for r in rows}
        with open(META_FILE, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not r.get("pattern_id") or r.get("file") in new_files:
                    continue
                if r["pattern_id"] not in this_run or Path(r["file"]).exists():
                    kept.append(r)
    all_rows = kept + rows

    DATA_DIR.mkdir(exist_ok=True)
    fields = ["pattern_id", "pattern", "project_id", "username", "photo_id", "url", "file"]
    with open(META_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n{len(rows)} images from this run + {len(kept)} kept from before "
          f"= {len(all_rows)} listed in {META_FILE}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delay", type=float, default=1.0,
                    help="seconds between API calls (default 1.0)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("patterns", help="list a designer's patterns")
    p.add_argument("--designer", default="PetiteKnit")
    p.add_argument("--out", default="patterns.csv")
    p.set_defaults(func=cmd_patterns)

    p = sub.add_parser("probe", help="print raw JSON for one project result")
    p.add_argument("--pattern-id", type=int, required=True)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("download", help="download photos for chosen patterns")
    p.add_argument("--pattern-ids", type=int, nargs="+", required=True)
    p.add_argument("--max-projects", type=int, default=400)
    p.add_argument("--add", type=int, default=None, metavar="N",
                   help="download N NEW projects per pattern (not counting ones "
                        "already in data/raw/ or data/rejected/); overrides "
                        "--max-projects")
    p.add_argument("--all-photos", action="store_true")
    p.add_argument("--include-unfinished", action="store_true",
                   help="also keep projects not marked Finished (default: skip them)")
    p.add_argument("--param", action="append", default=[],
                   help="extra search filter KEY=VALUE copied from the "
                        "ravelry.com project-search URL; can repeat")
    p.set_defaults(func=cmd_download)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
