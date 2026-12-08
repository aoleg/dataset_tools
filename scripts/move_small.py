"""Move images smaller than 512x512 pixels in area, with their sidecars, out of a dataset.

An image whose width x height is below MIN_SIDE squared (512 x 512 =
262,144 pixels by default; --min sets the side) is moved to
"<folder>_backup/<same relative path>", next to the folder, so the directory
tree is kept. The folder is next to the dataset, not inside it, because a
trainer that reads all subfolders (Ostris AI Toolkit) would train it.

Every file of the image's name in its folder moves with it: captions (.txt,
.short, .caption, .json, ...), caches and anything else, and its face mask in
"_controls". When another image of the same name stays (a.jpg small, a.png
not), its sidecars are copied, not moved, so the image that stays keeps them.

"<folder>_backup" is the backup folder that the other dataset tools share,
marked by MARK; it is made with the mark when it is missing. A folder of that
name without the mark is someone else's, and the script stops. A file is never
written over: an image whose file, sidecar or mask exists in the backup
already (the original that another tool backed up) stays where it is and is
listed. Each move is logged in "<folder>_backup/_move_small/moves.jsonl".

Not scanned: folders whose names start with a dot, the output folders of the
dataset tools (EXCLUDES), and any folder marked with MARK. An image that
cannot be read stays and is listed.

Usage:
    python move_small.py [folder] [--min 512] [--dry-run] [--quiet]
"""

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

Image.MAX_IMAGE_PIXELS = None   # only the header is read

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".heic", ".heif", ".bmp", ".tif", ".tiff",
              ".jxl"}
MASK_EXTS = (".jpg", ".jpeg", ".png", ".webp")
MASKS_DIRNAME = "_controls"
EXCLUDES = {"_uncaptioned", "_controls", "masks", "faces", "_backup", "_duplicates", "_prep",
            "_classify", "_embeddings", "_reframed", "_pipeline"}
MARK = "_dataset_tools.json"    # marks a folder the dataset tools made next to a dataset
BACKUP_SUFFIX = "_backup"
LOG_DIRNAME = "_move_small"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def scan(root, quiet):
    """Yield (folder, file names) for every scanned folder, in name order."""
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
        if not quiet:
            print(f"Scanning: {folder}")
        subdirs, files = [], []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if not entry.name.startswith(".") and entry.name not in EXCLUDES:
                        subdirs.append(entry.path)
                    continue
            except OSError:
                continue
            files.append(entry.name)
        yield folder, files
        stack.extend(reversed(subdirs))


def pixels(path):
    """Width x height from the header, or None when the file cannot be read."""
    try:
        with Image.open(path) as im:
            w, h = im.size
        return w * h
    except Exception:   # noqa: BLE001 - any decoder failure means "cannot read"
        return None


def groups(folder, files):
    """Return [(image name, [sidecar names], twin stays?)] for the images of one folder."""
    by_stem = {}
    for name in files:
        by_stem.setdefault(os.path.splitext(name)[0].lower(), []).append(name)
    out = []
    for names in by_stem.values():
        images = [n for n in names if os.path.splitext(n)[1].lower() in IMAGE_EXTS]
        others = [n for n in names if n not in images and n != MARK]
        for img in images:
            out.append((img, others, len(images) > 1))
    return out


def masks_of(folder, stem):
    mdir = os.path.join(folder, MASKS_DIRNAME)
    return [os.path.join(mdir, stem + e) for e in MASK_EXTS if os.path.isfile(os.path.join(mdir, stem + e))]


def main():
    ap = argparse.ArgumentParser(
        description="Move images with fewer pixels than MIN x MIN, with every file of their name, into "
                    "<folder>_backup next to the folder, keeping the directory tree.")
    ap.add_argument("folder", nargs="?", default=".", help="dataset folder (default: current folder)")
    ap.add_argument("--min", type=int, default=512, metavar="SIDE",
                    help="move images with fewer pixels than SIDE x SIDE (default 512)")
    ap.add_argument("-n", "--dry-run", action="store_true", help="only print what would be moved")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the summary and the problems")
    ap.add_argument("--threads", type=int, default=8, help="header reader threads (default 8)")
    args = ap.parse_args()

    root = os.path.abspath(args.folder)
    if not os.path.isdir(root):
        sys.exit(f"Not a folder: {root}")
    if os.path.dirname(root) == root:
        sys.exit(f"{root}: a drive root has no folder next to it for its backup; use a subfolder")
    if os.path.isfile(os.path.join(root, MARK)):
        sys.exit(f"{root} is a folder the dataset tools made (it holds {MARK}), not a dataset")
    backup = root + BACKUP_SUFFIX
    if os.path.exists(backup) and not os.path.isfile(os.path.join(backup, MARK)) and (
            not os.path.isdir(backup) or os.listdir(backup)):
        sys.exit(f"{backup} exists and was not made by the dataset tools; rename it or move it away")
    limit = args.min * args.min

    mode = " (dry run, nothing moves)" if args.dry_run else ""
    print(f"===== Moving images under {args.min}x{args.min} = {limit:,} pixels from {root} "
          f"to {backup}{mode} =====")
    t0 = time.perf_counter()
    items = [(folder, *g) for folder, files in scan(root, args.quiet) for g in groups(folder, files)]
    with ThreadPoolExecutor(max(1, args.threads)) as pool:
        sizes = list(pool.map(lambda it: pixels(os.path.join(it[0], it[1])), items))

    def rel(p):
        return os.path.relpath(p, root)

    plan, unreadable, blocked = [], [], []
    for (folder, img, sidecars, twin), px in zip(items, sizes, strict=True):
        src = os.path.join(folder, img)
        if px is None:
            unreadable.append(src)
            continue
        if px >= limit:
            continue
        stem = os.path.splitext(img)[0]
        files = [(src, False)] + [(os.path.join(folder, s), twin) for s in sidecars]
        files += [(m, twin) for m in masks_of(folder, stem)]
        pairs = [(s, os.path.join(backup, rel(s)), copy) for s, copy in files]
        clash = [d for _, d, _ in pairs if os.path.exists(d)]
        if clash:
            blocked.append((src, clash[0]))
            continue
        plan.append((src, px, pairs))

    if not args.quiet:
        for src, px, pairs in plan:
            extra = len(pairs) - 1
            print(f"  move   {rel(src)}  ({px:,} px" + (f", {extra} more file(s)" if extra else "") + ")")
    for src in unreadable:
        print(f"  leave  {rel(src)}  (cannot read the image)")
    for src, clash in blocked:
        print(f"  leave  {rel(src)}  (exists in the backup already: {os.path.relpath(clash, backup)})")

    moved = files_moved = failed = 0
    if not args.dry_run and plan:
        os.makedirs(backup, exist_ok=True)
        if not os.path.isfile(os.path.join(backup, MARK)):
            with open(os.path.join(backup, MARK), "w", encoding="utf-8") as f:
                f.write(json.dumps({"made_by": "dataset_tools", "dataset": os.path.basename(root)}) + "\n")
        os.makedirs(os.path.join(backup, LOG_DIRNAME), exist_ok=True)
        with open(os.path.join(backup, LOG_DIRNAME, "moves.jsonl"), "a", encoding="utf-8") as log:
            for src, px, pairs in plan:
                done = []
                try:
                    for s, d, copy in pairs:
                        os.makedirs(os.path.dirname(d), exist_ok=True)
                        if copy:
                            shutil.copy2(s, d)
                        else:
                            shutil.move(s, d)
                        done.append({"from": rel(s), "to": os.path.relpath(d, backup), "copied": copy})
                except OSError as e:
                    print(f"  FAILED to move {rel(src)}: {e}", file=sys.stderr)
                    failed += 1
                if done:
                    log.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pixels": px,
                                          "files": done}, ensure_ascii=False) + "\n")
                    files_moved += len(done)
                    moved += any(f["from"] == rel(src) for f in done)

    dt = time.perf_counter() - t0
    if args.dry_run:
        line = f"Images: {len(items)}   Would move: {len(plan)} ({sum(len(p) for _, _, p in plan)} files)"
    else:
        line = f"Images: {len(items)}   Moved: {moved} ({files_moved} files)"
    line += f"   Unreadable: {len(unreadable)}   Blocked by the backup: {len(blocked)}"
    if failed:
        line += f"   Failed: {failed}"
    print()
    print(f"{line}   ({dt:.2f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
