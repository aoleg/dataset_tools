"""Write a .txt caption next to every image in the current folder and its subfolders.

Run it from the folder to tag; it takes no arguments:

    python tag_subfolders.py

Every image gets "name.txt" holding CAPTION (below) with its templates filled in.
An existing "name.txt" is overwritten.

CAPTION templates (anything else in CAPTION is written as-is):

    {folder}          name of the folder that holds the image, as-is
                      "#110 Travel poster, 1930s" -> "#110 Travel poster, 1930s"
    {folder-cleaned}  the same name without numbers and special characters
                      "#110 Travel poster, 1930s" -> "Travel poster"
    {parent}          name of the folder one level above the image's folder, as-is
                      "historic posters" -> "historic posters"
    {parent-cleaned}  the same name without numbers and special characters
                      "art-deco poster 1" -> "art-deco poster"
    {file}            the image's file name without its extension, as-is
                      "102348-travel-poster 523.jpg" -> "102348-travel-poster 523"
    {file-cleaned}    the same name without numbers and special characters
                      "102348-travel-poster 523.jpg" -> "travel poster"
    {tag} or {tags}   the text of the image's existing .txt caption, or nothing if there is none

Cleaning drops every word that holds a digit ("#110", "1930s", "1"), turns "_" into a space,
removes every character that is not a letter, a space, "-" or "'", and keeps a "-" or "'"
only inside a word ("art-deco"). In {file-cleaned} a "-" or "." also separates words,
so "travel-poster" becomes "travel poster".

The written caption never ends with "," or whitespace (it may end with "."). Empty items
left by an empty template are removed: "{tags}, poster" with no old caption gives "poster".
An image whose caption comes out empty gets no .txt file.

Note: {tags} reads the .txt that an earlier run of this script wrote. Running the script
twice with {tags} in CAPTION repeats the rest of CAPTION.

Not scanned: folders whose names start with a dot, the output folders of the dataset
tools (EXCLUDES), and any folder marked with MARK.
"""

import os
import re
import sys

# ---------------------------------------------------------------------------
# Edit this line. Examples:
#   CAPTION = "historic poster"
#   CAPTION = "{folder-cleaned}, {parent-cleaned}"
#   CAPTION = "{folder-cleaned}, {tags}"
CAPTION = "{folder-cleaned}, {parent-cleaned}, {tags}"
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
EXCLUDES = {"_uncaptioned", "_controls", "masks", "faces", "_backup", "_duplicates", "_prep",
            "_classify", "_embeddings", "_reframed", "_pipeline"}
MARK = "_dataset_tools.json"    # marks a folder the dataset tools made next to a dataset

TEMPLATE = re.compile(r"\{(folder-cleaned|folder|parent-cleaned|parent|file-cleaned|file|tags|tag)\}",
                      re.IGNORECASE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def clean_name(name, separators="_"):
    """Drop words with digits and special characters: "#110 Travel poster, 1930s" -> "Travel poster".

    Each character in separators is read as a space first.
    """
    for ch in separators:
        name = name.replace(ch, " ")
    words = []
    for word in name.split():
        if any(ch.isdigit() for ch in word):
            continue
        word = "".join(ch for ch in word if ch.isalpha() or ch in "-'").strip("-'")
        if word:
            words.append(word)
    return " ".join(words)


def tidy(text):
    """Remove empty comma items and any trailing "," or whitespace."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r",[ \t]*(?=,)", "", text)           # "a, , b" -> "a, b"
    text = re.sub(r"[ \t]+,", ",", text)               # "a , b"  -> "a, b"
    text = text.lstrip(", \t\r\n")
    return text.rstrip(", \t\r\n")


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


def build_caption(image_path, old_caption):
    folder_path = os.path.dirname(os.path.abspath(image_path))
    folder = os.path.basename(folder_path)
    parent = os.path.basename(os.path.dirname(folder_path))
    stem = os.path.splitext(os.path.basename(image_path))[0]
    values = {
        "folder": folder,
        "folder-cleaned": clean_name(folder),
        "parent": parent,
        "parent-cleaned": clean_name(parent),
        "file": stem,
        "file-cleaned": clean_name(stem, separators="_-."),
        "tag": old_caption,
        "tags": old_caption,
    }
    return tidy(TEMPLATE.sub(lambda m: values[m.group(1).lower()], CAPTION))


def main():
    root = os.getcwd()
    written = skipped = failed = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if not d.startswith(".") and d not in EXCLUDES
                             and not os.path.exists(os.path.join(dirpath, d, MARK)))
        for name in sorted(filenames):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in IMAGE_EXTS:
                continue
            image_path = os.path.join(dirpath, name)
            txt_path = os.path.join(dirpath, stem + ".txt")
            try:
                caption = build_caption(image_path, read_text(txt_path))
                if not caption:
                    skipped += 1
                    continue
                with open(txt_path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(caption)
                written += 1
            except OSError as e:
                print(f"FAILED {txt_path}: {e}", file=sys.stderr)
                failed += 1
            else:
                print(f"{os.path.relpath(txt_path, root)}: {caption}")
    print(f"\n{written} captions written, {skipped} empty (no file), {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
