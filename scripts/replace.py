"""Replace one string with another in every caption in the current folder and its subfolders.

Run it from the folder to change; it takes no arguments:

    python replace.py

Edit STRING1 (what to find) and STRING2 (what to put in its place) below.

Captions changed: .txt, .short, .medium, .caption and .json files (SIDECAR_EXTS). A .json file is
changed only when it holds a JSON object with a "caption" key (the MOSS-Image caption
format). In it only string values are changed, never keys or the JSON structure; other
.json files (manifests, tool records) are left alone.

Case rule. When neither STRING1 nor STRING2 holds a capital letter, the search ignores case
and the replacement follows the case of the text it replaces:

    STRING1 = "string1", STRING2 = "string2"
    "string1" -> "string2"
    "String1" -> "String2"    (a capital first letter stays capital, as at the start of a sentence)
    "STRING1" -> "string2"    (all capitals is not kept)

When STRING1 or STRING2 holds a capital letter, the search is exact (case matters) and
STRING2 is written as typed.

The match is plain text, not whole words: "cat" also matches inside "category".

A changed file keeps its encoding (UTF-8, with or without a byte order mark), its line
endings and, for JSON, its indentation. Not scanned: folders whose names start with a dot,
the output folders of the dataset tools (EXCLUDES), and any folder marked with MARK.
"""

import json
import os
import re
import sys

# ---------------------------------------------------------------------------
# Edit these two lines.
STRING1 = "string1"     # what to find
STRING2 = "string2"     # what to put in its place
# ---------------------------------------------------------------------------

SIDECAR_EXTS = {".txt", ".short", ".medium", ".caption", ".json"}
EXCLUDES = {"_uncaptioned", "_controls", "masks", "faces", "_backup", "_duplicates", "_prep",
            "_classify", "_embeddings", "_reframed", "_pipeline"}
MARK = "_dataset_tools.json"    # marks a folder the dataset tools made next to a dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def has_capital(text):
    return any(ch.isupper() for ch in text)


CASE_RULE = not has_capital(STRING1) and not has_capital(STRING2)
PATTERN = re.compile(re.escape(STRING1), re.IGNORECASE if CASE_RULE else 0)


def capitalize_first(text):
    """Make the first letter capital: "string2" -> "String2"."""
    for i, ch in enumerate(text):
        if ch.isalpha():
            return text[:i] + ch.upper() + text[i + 1:]
    return text


def replacement(match):
    if not CASE_RULE:
        return STRING2
    letters = [ch for ch in match.group(0) if ch.isalpha()]
    all_caps = len(letters) > 1 and all(ch.isupper() for ch in letters)
    if letters and letters[0].isupper() and not all_caps:
        return capitalize_first(STRING2)
    return STRING2


def replace_text(text):
    """Return (new text, number of replacements)."""
    return PATTERN.subn(replacement, text)


def replace_values(node):
    """Replace in every string value of a JSON document; keys are kept. Return (node, count)."""
    if isinstance(node, str):
        return replace_text(node)
    if isinstance(node, list):
        total = 0
        for i, item in enumerate(node):
            node[i], n = replace_values(item)
            total += n
        return node, total
    if isinstance(node, dict):
        total = 0
        for key, value in node.items():
            node[key], n = replace_values(value)
            total += n
        return node, total
    return node, 0


def dump_like(doc, original):
    """Write doc as JSON in the layout of the original text (indent, final newline)."""
    m = re.match(r"\s*[{\[][ \t]*\r?\n([ \t]+)\S", original)
    if m:
        text = json.dumps(doc, ensure_ascii=False, indent=m.group(1))
    else:
        text = json.dumps(doc, ensure_ascii=False)
    if original.endswith("\n"):
        text += "\n"
    if "\r\n" in original:
        text = text.replace("\n", "\r\n")
    return text


def process(path):
    """Change one caption file; return the number of replacements (0 if unchanged)."""
    with open(path, "rb") as f:
        raw = f.read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    if os.path.splitext(path)[1].lower() == ".json":
        try:
            doc = json.loads(text)
        except ValueError:
            return 0
        if not isinstance(doc, dict) or "caption" not in doc:
            return 0
        doc, count = replace_values(doc)
        new_text = dump_like(doc, text) if count else text
    else:
        new_text, count = replace_text(text)
    if count and new_text != text:
        with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
            f.write(new_text)
        return count
    return 0


def main():
    if not STRING1:
        print("STRING1 is empty: nothing to find.", file=sys.stderr)
        return 1
    root = os.getcwd()
    print(f'Replacing "{STRING1}" with "{STRING2}"'
          + (" (case ignored, first capital kept)" if CASE_RULE else " (exact case)"))
    files = replacements = failed = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if not d.startswith(".") and d not in EXCLUDES
                             and not os.path.exists(os.path.join(dirpath, d, MARK)))
        for name in sorted(filenames):
            if os.path.splitext(name)[1].lower() not in SIDECAR_EXTS or name == MARK:
                continue
            path = os.path.join(dirpath, name)
            try:
                count = process(path)
            except (OSError, UnicodeDecodeError) as e:
                print(f"FAILED {path}: {e}", file=sys.stderr)
                failed += 1
                continue
            if count:
                files += 1
                replacements += count
                print(f"{os.path.relpath(path, root)}: {count}")
    print(f"\n{replacements} replacements in {files} files, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
