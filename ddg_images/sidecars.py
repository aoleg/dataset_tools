#!/usr/bin/env python3
"""
Write the search text of each downloaded image into a sidecar next to it.

    python sidecars.py <output folder> [--overwrite] [--dry-run] [--ext .txt]

Reads only the metadata.csv of a ddg_images output folder. For every image that
the CSV logs as `ok` or `duplicate`, it writes <stem>.txt next to the file: one
line for each distinct search that found the image, in the form

    query,folder,page,title

for a captioning model to read as metadata (TagGUI puts the text of <stem>.txt
into the prompt as {tags}).

Rules:
- The `ok` row comes first, then the `duplicate` rows (other searches that found
  the same content), each in CSV order. A line that repeats the query, folder
  and title of an earlier line is left out, even with another page.
- `folder` is the folder of the query's group. A duplicate row logs the folder
  of the earlier copy instead; when the query has rows of its own elsewhere in
  the CSV, all in one folder, that folder is used.
- A search by image (query `image: <file or URL>`) gets the query
  "search by image": the path of the sample image is not written.
- Line breaks, tabs and runs of spaces become one space. The title is the last
  field and keeps its commas. A comma in the query or the folder becomes a
  semicolon, so the first three commas of a line are always the separators.
- Files are found by name anywhere under the output folder, so moved images get
  their sidecar where they are now. A deleted image gets none. A name found in
  two places gets a sidecar in both.
- An existing sidecar is kept unless --overwrite is given.

Only the standard library is used.
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

USED = ("ok", "duplicate")          # the statuses that point at a saved file
IMAGE_QUERY = "image:"              # a search by image logs "image: <file or URL>" as its query
IMAGE_QUERY_TEXT = "search by image"
SPACE = re.compile(r"\s+")          # also NBSP and the other Unicode spaces


def clean(text, comma=False):
    """One line of text; with comma=True, its commas become semicolons."""
    text = SPACE.sub(" ", text or "").strip()
    return text.replace(",", ";") if comma else text


def read_rows(csv_path):
    csv.field_size_limit(2**31 - 1)  # a C long on Windows
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"query", "folder", "page", "title", "file", "status"} - set(reader.fieldnames or [])
        if missing:
            sys.exit(f"{csv_path} has no column {', '.join(sorted(missing))}: not a ddg_images metadata.csv")
        return list(reader)


def query_folders(rows):
    """query -> its folder, for queries whose own (non-duplicate) rows are all in one folder."""
    seen = {}
    for r in rows:
        if r.get("status") != "duplicate" and r.get("query"):
            seen.setdefault(r["query"], set()).add(r.get("folder") or "")
    return {q: next(iter(f)) for q, f in seen.items() if len(f) == 1}


def sidecar_lines(rows):
    """file name (lower case) -> the lines of its sidecar."""
    folder_of = query_folders(rows)
    by_file = {}
    for rank, status in enumerate(USED):  # the ok rows first, then the duplicates
        for r in rows:
            if r.get("status") != status or not r.get("file"):
                continue
            query = r.get("query") or ""
            if query.startswith(IMAGE_QUERY):
                query_text = IMAGE_QUERY_TEXT
            else:
                query_text = query
            folder = r.get("folder") or ""
            if rank:
                folder = folder_of.get(query, folder)
            key = (clean(query_text, True), clean(folder, True), clean(r.get("title")))
            entry = by_file.setdefault(r["file"].casefold(), {})
            if key not in entry:
                entry[key] = clean(r.get("page"), True)
    return {name: [",".join((q, f, page, t)) for (q, f, t), page in entry.items()]
            for name, entry in by_file.items()}


def index_files(outdir, names):
    """file name (lower case) -> every path under outdir with that name, for the names wanted."""
    found = {}
    for root, _dirs, files in os.walk(outdir):
        for fn in files:
            key = fn.casefold()
            if key in names:
                found.setdefault(key, []).append(Path(root) / fn)
    return found


def main():
    ap = argparse.ArgumentParser(
        description="Write the search text of each image of a ddg_images output folder into <stem>.txt "
                    "next to it, from its metadata.csv.")
    ap.add_argument("folder", help="the ddg_images output folder (or its metadata.csv)")
    ap.add_argument("--overwrite", action="store_true", help="replace sidecars that exist; by default they are kept")
    ap.add_argument("--dry-run", action="store_true", help="count and show examples, write nothing")
    ap.add_argument("--ext", default=".txt", help="sidecar extension (default .txt)")
    args = ap.parse_args()

    path = Path(args.folder)
    csv_path = path if path.is_file() else path / "metadata.csv"
    outdir = csv_path.parent
    if not csv_path.is_file():
        sys.exit(f"{csv_path} not found")
    ext = args.ext if args.ext.startswith(".") else "." + args.ext

    rows = read_rows(csv_path)
    lines = sidecar_lines(rows)
    paths = index_files(outdir, set(lines))

    written = kept = gone = 0
    shown = 0
    for name, text_lines in lines.items():
        images = paths.get(name)
        if not images:
            gone += 1
            continue
        text = "\n".join(text_lines) + "\n"
        for image in images:
            side = image.with_suffix(ext)
            if side.suffix.casefold() == image.suffix.casefold():
                sys.exit(f"--ext {ext} is the extension of the image {image.name}")
            if side.exists() and not args.overwrite:
                kept += 1
                continue
            if args.dry_run:
                if shown < 5:
                    print(f"{side.relative_to(outdir)}:\n  " + text.rstrip("\n").replace("\n", "\n  "))
                    shown += 1
            else:
                side.write_text(text, encoding="utf-8", newline="\n")
            written += 1

    multi = sum(1 for v in lines.values() if len(v) > 1)
    verb = "would write" if args.dry_run else "written"
    print(f"{len(rows)} rows, {len(lines)} images logged as saved ({multi} found by more than one search)")
    print(f"{ext} sidecars {verb}: {written}; kept (exist, no --overwrite): {kept}; "
          f"images no longer in {outdir}: {gone}")


if __name__ == "__main__":
    main()
