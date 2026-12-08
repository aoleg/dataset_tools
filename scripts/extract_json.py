"""Write the captions of JSON caption files into .txt, .short and .caption files, recursively.

A JSON caption "name.json" in the MOSS-Image format holds an object
{"caption": {"long": ..., "medium": ..., "short": ...}, ...}. Each of the
three fields that is a non-empty string is written next to the JSON file:

    long   -> name.txt
    short  -> name.short
    medium -> name.caption

A missing or empty field writes no file. A .json without a "caption" object
holding at least one of the three fields (a manifest, metadata, a tool record)
is skipped. An existing caption file is kept unless --overwrite is given.

Not scanned: folders whose names start with a dot, the output folders of the
dataset tools (EXCLUDES), and any folder marked with MARK.

Usage:
    python extract_json.py [folder] [--dry-run] [--overwrite] [--quiet]
"""

import argparse
import json
import os
import sys
import time

FIELDS = (("long", ".txt"), ("short", ".short"), ("medium", ".caption"))
EXCLUDES = {"_uncaptioned", "_controls", "masks", "faces", "_backup", "_duplicates", "_prep",
            "_classify", "_embeddings", "_reframed", "_pipeline"}
MARK = "_dataset_tools.json"    # marks a folder the dataset tools made next to a dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def read_captions(path):
    """Return {suffix: text} for the non-empty fields, or None for a JSON that is not a caption."""
    try:
        with open(path, "rb") as f:
            doc = json.loads(f.read().decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    caption = doc.get("caption") if isinstance(doc, dict) else None
    if not isinstance(caption, dict):
        return None
    out = {}
    for field, suffix in FIELDS:
        text = caption.get(field)
        if isinstance(text, str) and text.strip():
            out[suffix] = text.strip()
    return out or None


def json_files(root):
    """Yield the .json files of the tree, folders in name order."""
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name.lower())
        except OSError as e:
            print(f"  Cannot read folder: {e}", file=sys.stderr)
            continue
        if folder != root and any(e.name == MARK for e in entries):
            continue
        subdirs = []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if not entry.name.startswith(".") and entry.name not in EXCLUDES:
                        subdirs.append(entry.path)
                    continue
            except OSError:
                continue
            if entry.name.lower().endswith(".json") and entry.name != MARK:
                yield entry.path
        stack.extend(reversed(subdirs))


def main():
    ap = argparse.ArgumentParser(
        description="Write the long, short and medium captions of JSON caption files into .txt, .short and "
                    ".caption files next to them, in the folder and all its subfolders.")
    ap.add_argument("folder", nargs="?", default=".", help="root folder (default: current folder)")
    ap.add_argument("-n", "--dry-run", action="store_true", help="only print what would be written")
    ap.add_argument("--overwrite", action="store_true", help="replace caption files that exist already")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the summary and the errors")
    args = ap.parse_args()

    root = os.path.abspath(args.folder)
    if not os.path.isdir(root):
        sys.exit(f"Not a folder: {root}")

    mode = " (dry run, nothing is written)" if args.dry_run else ""
    print(f"===== Extracting JSON captions in {root} and all subfolders{mode} =====")
    t0 = time.perf_counter()
    jsons = captions = skipped = written = same = kept = failed = 0
    for path in json_files(root):
        jsons += 1
        found = read_captions(path)
        if found is None:
            skipped += 1
            if not args.quiet:
                print(f"  skip   {os.path.relpath(path, root)}  (no caption fields)")
            continue
        captions += 1
        stem = os.path.splitext(path)[0]
        for suffix, text in found.items():
            target = stem + suffix
            rel = os.path.relpath(target, root)
            if os.path.exists(target):
                try:
                    with open(target, encoding="utf-8-sig") as f:
                        if f.read().strip() == text:
                            same += 1
                            continue
                except (OSError, UnicodeDecodeError):
                    pass
                if not args.overwrite:
                    kept += 1
                    if not args.quiet:
                        print(f"  keep   {rel}  (exists, differs; --overwrite replaces it)")
                    continue
            if not args.quiet:
                print(f"  write  {rel}")
            if args.dry_run:
                written += 1
                continue
            try:
                with open(target, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
            except OSError as e:
                print(f"  FAILED to write {rel}: {e}", file=sys.stderr)
                failed += 1
            else:
                written += 1

    dt = time.perf_counter() - t0
    verb = "Would write" if args.dry_run else "Written"
    line = (f"JSON files: {jsons}   Captions: {captions}   Not captions: {skipped}   {verb}: {written}   "
            f"Already the same: {same}   Kept (differ): {kept}")
    if failed:
        line += f"   Failed: {failed}"
    print()
    print(f"{line}   ({dt:.2f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
