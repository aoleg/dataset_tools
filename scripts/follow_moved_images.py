"""Move caption sidecars after their images, delete those of deleted images.

For hand curation: delete images or move them between folders in Explorer,
leave their captions behind, then run this script. A caption "name.txt",
"name.short", "name.medium", "name.caption" or "name.json" whose folder has
no image "name.*" is an orphan:

- when exactly one other folder of the tree has an image "name.*" and no
  caption of that name yet, the orphan moves there;
- when no folder has an image "name.*", the image was deleted, and the orphan
  is deleted too (no backup);
- when the image's folder has a caption of that name already, the orphan is
  deleted if the two files are identical and left alone otherwise;
- when several folders have an image "name.*" without that caption, the
  orphan is left alone (ambiguous).

Image names are compared without case. A .json is a caption only when it holds
a JSON object with a "caption" key; other .json files are never touched.

The script scans the whole tree first, prints the plan, then does all the
moves and deletes in one go. --dry-run prints the plan only. A tree without
any image stops the script, because every caption would count as deleted.

Not scanned: folders whose names start with a dot, the output folders of the
dataset tools (EXCLUDES), and any folder marked with MARK.

Usage:
    python follow_moved_images.py [folder] [--dry-run] [--quiet]
"""

import argparse
import filecmp
import json
import os
import shutil
import sys
import time
from collections import defaultdict

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".heic", ".heif", ".bmp", ".tif", ".tiff",
              ".jxl"}
CAPTION_EXTS = {".txt", ".short", ".medium", ".caption", ".json"}
JSON_EXT = ".json"
EXCLUDES = {"_uncaptioned", "_controls", "masks", "faces", "_backup", "_duplicates", "_prep",
            "_classify", "_embeddings", "_reframed", "_pipeline"}
MARK = "_dataset_tools.json"    # marks a folder the dataset tools made next to a dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def is_caption(path):
    """True for every caption file but a .json that is not a JSON caption."""
    if os.path.splitext(path)[1].lower() != JSON_EXT:
        return True
    try:
        with open(path, "rb") as f:
            doc = json.loads(f.read().decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    return isinstance(doc, dict) and "caption" in doc


def scan(root, quiet):
    """Return (folders, image_dirs, captions).

    image_dirs: lower-case stem -> set of folders that hold an image of that stem.
    captions:   list of (folder, file name, lower-case stem).
    """
    image_dirs = defaultdict(set)
    captions = []
    folders = 0
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError as e:
            print(f"  Cannot read folder: {e}", file=sys.stderr)
            continue
        if folder != root and any(e.name == MARK for e in entries):
            continue
        folders += 1
        if not quiet:
            print(f"Scanning: {folder}")
        subdirs = []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if not entry.name.startswith(".") and entry.name not in EXCLUDES:
                        subdirs.append(entry.path)
                    continue
            except OSError:
                continue
            stem, ext = os.path.splitext(entry.name)
            ext = ext.lower()
            if ext in IMAGE_EXTS:
                image_dirs[stem.lower()].add(folder)
            elif ext in CAPTION_EXTS and entry.name != MARK:
                captions.append((folder, entry.name, stem.lower()))
        stack.extend(sorted(subdirs, key=str.lower, reverse=True))
    return folders, image_dirs, captions


def plan(image_dirs, captions, root):
    """Return (moves, deletes, kept, skipped).

    moves:   list of (source path, target path)
    deletes: list of (path, reason)
    skipped: list of (path, reason) for orphans left alone
    """
    def rel(p):
        return os.path.relpath(p, root)

    moves, deletes, skipped = [], [], []
    kept = 0
    taken = set()   # lower-case target paths of the planned moves
    for folder, name, stem in captions:
        if folder in image_dirs.get(stem, ()):
            kept += 1
            continue
        path = os.path.join(folder, name)
        if not is_caption(path):
            continue
        homes = sorted(image_dirs.get(stem, ()), key=str.lower)
        if not homes:
            deletes.append((path, "image deleted"))
            continue
        free, same, different, claimed = [], [], [], []
        for home in homes:
            target = os.path.join(home, name)
            if target.lower() in taken:
                claimed.append(target)
            elif not os.path.exists(target):
                free.append(target)
            elif filecmp.cmp(path, target, shallow=False):
                same.append(target)
            else:
                different.append(target)
        if len(free) == 1 and not same:
            moves.append((path, free[0]))
            taken.add(free[0].lower())
        elif len(free) > 1:
            where = ", ".join(rel(os.path.dirname(t)) for t in free)
            skipped.append((path, f"ambiguous: images of this name in {where}"))
        elif same:
            deletes.append((path, "identical copy next to the image"))
        elif claimed and not different:
            skipped.append((path, f"another caption of this name moves to {rel(os.path.dirname(claimed[0]))}"))
        else:
            skipped.append((path, f"the image has a different caption already: {rel(different[0])}"))
    return moves, deletes, kept, skipped


def main():
    ap = argparse.ArgumentParser(
        description="Move .txt, .short, .medium, .caption and .json caption sidecars to the folder their image was "
                    "moved to, and delete those of deleted images (a .json only when it holds a \"caption\" key).")
    ap.add_argument("folder", nargs="?", default=".", help="root folder (default: current folder)")
    ap.add_argument("-n", "--dry-run", action="store_true", help="only print what would be moved and deleted")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the summary and the problems")
    args = ap.parse_args()

    root = os.path.abspath(args.folder)
    if not os.path.isdir(root):
        sys.exit(f"Not a folder: {root}")

    mode = " (dry run, nothing changes)" if args.dry_run else ""
    print(f"===== Following moved and deleted images in {root} and all subfolders{mode} =====")
    t0 = time.perf_counter()
    folders, image_dirs, captions = scan(root, args.quiet)
    images = sum(len(d) for d in image_dirs.values())
    if not images:
        sys.exit(f"No images in {root}: every caption would count as deleted, so nothing is done.")
    moves, deletes, kept, skipped = plan(image_dirs, captions, root)

    def rel(p):
        return os.path.relpath(p, root)

    print()
    if not args.quiet:
        for src, dst in moves:
            print(f"  move   {rel(src)}  ->  {rel(os.path.dirname(dst))}")
        for path, reason in deletes:
            print(f"  delete {rel(path)}  ({reason})")
    for path, reason in skipped:
        print(f"  leave  {rel(path)}  ({reason})")

    failed = 0
    if not args.dry_run:
        for src, dst in moves:
            try:
                shutil.move(src, dst)
            except OSError as e:
                print(f"  FAILED to move {rel(src)}: {e}", file=sys.stderr)
                failed += 1
        for path, _ in deletes:
            try:
                os.remove(path)
            except OSError as e:
                print(f"  FAILED to delete {rel(path)}: {e}", file=sys.stderr)
                failed += 1

    dt = time.perf_counter() - t0
    would = "Would " if args.dry_run else ""
    line = (f"Folders: {folders}   Images: {images}   Captions in place: {kept}   "
            f"{would}{'move' if would else 'Moved'}: {len(moves)}   {would}{'delete' if would else 'Deleted'}: "
            f"{len(deletes)}   Left alone: {len(skipped)}")
    if failed:
        line += f"   Failed: {failed}"
    print()
    print(f"{line}   ({dt:.2f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
