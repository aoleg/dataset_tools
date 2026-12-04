# Deduplicate

`dedup.py` finds copies of the same picture in one or more image folders and moves the worse copies out. It is for raw downloads, where the same picture often arrives several times: as other scans, at other sizes, with borders or watermarks, cropped, or as a shop mock-up on a wall or in a frame.

All folders that you give, with all their subfolders, form one pool. In each group of copies the best copy stays. Every other copy moves to a `<folder>_duplicates` folder next to the folder that you gave, together with its sidecars: every other file with the same name and a different extension, such as `.txt`, `.short`, `.json` or `.npz`. If the copy that stays lacks a caption file that a moved copy has, that caption file is also copied next to the copy that stays. Nothing is deleted, and `--undo` puts the files back.

A folder can also be a curated collection, given with `--sorted`. Then a better copy from a raw folder moves into the collection, under the name of the copy it replaces, and the collection's captions and other sidecars stay as they are. See [Sorted folders](#sorted-folders).

A folder can also be a frozen reference, given with `--frozen`, for example a finished dataset that new downloads are checked against. Nothing in a frozen folder is ever moved, renamed, deleted or written, and nothing is written next to it. A download that is a copy of a frozen image moves out of the download folder. See [Frozen folders](#frozen-folders).

## Install

On Windows, run `install.bat`. It needs Python 3.10 or newer. It creates the shared `..\venv` folder when it is missing and installs Pillow, numpy, imagehash and OpenCV into it. It needs no GPU. The virtual environment is shared by all tools of this repository: it is the `venv` folder in the repository root, next to the tool folders, and each tool's `install.bat` installs only its own dependencies into it. Only `--watermark` needs more: the [watermark](../watermark/README.md) tool's `install.bat`, which brings torch, ultralytics, transformers and the detector into the same `venv`.

Without `install.bat`:

```
pip install -r requirements.txt
```

## Usage

```
run.bat <folder> [<folder> ...] [options]
```

Examples:

```
run.bat D:\data\downloads
run.bat D:\data\posters D:\data\photos --dry-run
run.bat D:\data\posters D:\data\photos --undo
run.bat D:\data\downloads --sorted D:\data\collection --dry-run
run.bat D:\data\downloads1 D:\data\downloads2 --frozen D:\data\dataset\part1 --frozen D:\data\dataset\part2 --dry-run
```

You can also drop a folder onto `run.bat` in Explorer. There is no prompt: the tool scans, decides and moves. Use `--dry-run` first if you want to read the plan before anything moves.

| option | default | meaning |
|---|---|---|
| `--match` | `loose` | `loose`: hashes plus a feature check; finds other scans, crops, borders, frames, mock-ups and watermarks. `strict`: resized and recompressed copies, hashes only. `exact`: identical files only. |
| `--dry-run` | off | write `hashes.json` and `plan.json`, move nothing |
| `--undo` | off | move the files of the last run back to where they were, and remove the files it copied (a copied file that was edited since stays). Give the same folders and `--sorted` folders as the run. |
| `--sorted FOLDER` | none | a curated folder whose subfolders are categories; can be given more than once. See [Sorted folders](#sorted-folders). |
| `--frozen FOLDER` | none | a reference folder that is never written to; can be given more than once. Its images are compared with the other folders, never with each other. See [Frozen folders](#frozen-folders). |
| `--sorted-copies` | `keep` | the same picture in several sorted folders: `keep` keeps every folder's copy and gives each the best copy; `one` keeps a single copy and moves the others out. See [Sorted folders](#sorted-folders). |
| `--promote-margin X` | 1.0 | the score margin a copy from an unsorted folder needs, in the same bucket, to replace a copy in a sorted folder; a larger bucket always qualifies |
| `--exclude NAME` | none | also skip folders with this name; can be given more than once |
| `--workers N` | CPU count - 1 | number of worker processes |
| `--gpu` | off | match the feature descriptors on the GPU with torch. torch is not part of this tool's requirements; it is in the shared `venv` once one of the GPU tools has been installed. Without torch or without a CUDA device the CPU is used, with a note. The results are the same either way. |
| `--review` | off | after the run, open the review tool full screen to check the groups by eye and change the kept copy. See [Review full screen](#review-full-screen-and-change-the-kept-copy). Not after `--dry-run`, because nothing has moved. |
| `--watermark` | off | run the watermark detector of the [watermark](../watermark/README.md) tool on the copies of every group: a clean copy stays over a watermarked one whatever their size, and the better watermarked copies are collected for cleaning. See [Watermarks](#watermarks). Needs the watermark tool installed. |
| `--watermark-conf X` | 0.3 | a copy whose strongest detection is X or more carries a watermark |
| `--watermark-clean X` | 0.1 | a copy whose strongest detection is below X is clean; between the two thresholds a copy is uncertain and never decides |
| `--watermark-detector` | `both` | which detector decides: `dino3` (fewer false positives on objects), `yolo11x` (sees emblem badges), or `both`, the strongest detection of either. See [Watermarks](#watermarks). |

Example of a run followed by the review:

```
run.bat D:\data\downloads --sorted D:\data\collection --review
```

The output folders of the dataset tools are never scanned, at any depth: `_classify` and `_embeddings` (classify), `_controls` and `faces` (face_masks, which writes near-identical images there; `masks` before 2026-10-11), and the old in-folder names `_duplicates` (this tool), `_prep` (k2prep) and `_backup` (the repair tools), from before these folders moved out next to the dataset. A folder that the dataset tools made next to a dataset (`<dataset>_backup`, `<dataset>_duplicates`, `_prep_<dataset>`), marked by `_dataset_tools.json`, is skipped whatever its name. Every other folder is scanned whatever its name, so a collection folder called `_1_posters` is fine as a root or below one. `--exclude` adds names to the list.

`run.bat` pauses at the end when it is started by double-click or drag-and-drop, or when the script fails. Set `NOPAUSE=1` to prevent this.

## Deduplicate curated collections

This is the workflow for a curated collection that receives new downloads. The rules are in [Sorted folders](#sorted-folders).

1. **Install once.** Run `install.bat` in this folder. It needs Python 3.10 or newer and creates the shared `..\venv` folder when it is missing. Nothing else to configure.

2. **Dry run first.** Give the raw download folders as plain arguments and each curated collection with `--sorted`:

   ```
   run.bat D:\data\downloads1 D:\data\downloads2 --sorted D:\data\collection --dry-run
   ```

   Nothing moves. The summary at the end tells you how many copies would move, how many raw copies would move into the collection, how many slots would be synced, and how many groups are left for review.

3. **Read the plan.** `plan.json` in the first folder's `_duplicates` folder opens with a `summary` block. Below it, each group shows the kept copy, every destination, and for collections the `slots`, `promote` and `sync` entries. Groups with a `review` field are the ones the tool refuses to decide, usually because a border, a frame or a footer differs. Those files stay where they are for you to look at. Two things are worth a glance before a real run: the `promote` entries, because they replace files in your collection, and raw sources that carry printed catalogue footers, because a footer passes on a hash match.

4. **Run.** The same command without `--dry-run`. There is no prompt. Nothing is deleted. Every moved file goes to the `_duplicates` folder of its own root (`<root>_duplicates`, next to it), under its original relative path, and every action is logged in `moves.jsonl`. Add `--review` to open the groups full screen right after the run and correct the tool's choices by eye, or run `compare.bat` later for sheets and a text list; see [Check the result by eye](#check-the-result-by-eye).

5. **Undo if needed.** The same folders, the same `--sorted` folders, plus `--undo`:

   ```
   run.bat D:\data\downloads1 D:\data\downloads2 --sorted D:\data\collection --undo
   ```

   It puts everything back, including the copies it placed into the collection, and skips any copied file you have edited since.

For larger datasets:

- The feature check is the slow step and grows with the number of images. About 2,000 images take around a minute cold. A second run reuses the three cache files in `_duplicates` and finishes in seconds, so run the dry run and the real run back to back.
- The same picture in several collection folders keeps every folder's copy and gives each the best one. If you want a single copy instead, add `--sorted-copies one`.
- The promotion margin defaults to 1.0 score points in the same bucket. Raise it with `--promote-margin` if too many near-equal copies move in, or lower it if you want every improvement.
- `_duplicates` folders are never scanned, so they are safe to leave in place between runs.
- Delete the `_duplicates` folders only when you no longer want to undo.

## Check the result by eye

`compare.bat` shows which files were judged copies of which, from the plan of the last run:

```
compare.bat D:\data\downloads --skip-exact
```

You can also drop a folder onto `compare.bat` in Explorer.

It reads `D:\data\downloads_duplicates\plan.json` (any folder of the run will do, the plan is the same in each) and writes `D:\data\downloads_duplicates\compare\pairs.txt`, one block per group with the kept file, every moved copy, where that copy is now, the match kind and the sizes, and one JPG sheet per group with the kept copy and the moved copies side by side, labelled. Groups that matched by features come first, because a border, a crop, a frame or a footer differed there and they are the ones to look at. Nothing is moved or changed.

| option | default | meaning |
|---|---|---|
| `--skip-exact` | off | leave out groups whose moved copies are byte-identical to the kept one; there is nothing to see there |
| `--only hash` or `--only features` | all | only groups with at least one moved copy of this match kind; `features` is the kind to check first |
| `--height N` | 360 | tile height of the sheets in pixels |
| `--out DIR` | `<folder>_duplicates\compare` | write the list and the sheets somewhere else |
| `--review` | off | then open the review tool on the same groups |

The sheets are for a quick look in Explorer. To judge quality, and to correct a choice, use the review tool below.

### Review full screen and change the kept copy

`review.bat` opens the groups of the last run full screen, one group per screen, drawn from the files themselves. It does not need the sheets. There are three ways to open it:

```
review.bat D:\data\downloads
run.bat D:\data\downloads --sorted D:\data\collection --review
compare.bat D:\data\downloads --skip-exact --review
```

The first opens the review of the last run in that folder at any time. The second runs the tool and opens the review right after it. The third builds the sheets and the list first, then opens the review.

Each screen shows the kept copy with a green frame and every moved copy, labelled with name, size, bucket, score, match kind and folder. Click a copy to choose it as the kept one; the frame turns yellow. When you move on to another group, the chosen copy returns to its place and the old kept copy moves to `_duplicates`, with its sidecars, like any other copy. Press `B` after the click to keep both instead: the copy returns and the kept copy stays. Every move is appended to `moves.jsonl`, so `--undo` of the run still puts everything back, including your changes.

| key | action |
|---|---|
| Right, Space | next group, applies your choice |
| Left | previous group, applies your choice |
| Home, End | first and last group |
| click | choose a copy as the kept one; click the kept copy to clear the choice |
| B | keep both: the chosen copy returns, the kept copy stays |
| U | clear the choice on this group |
| 1 to 9 | show one copy alone full screen; the same key or Esc returns |
| H | hide and show the help at the top |
| Esc | exit; the choice on the current group is discarded |

The help is shown at the top until you hide it. Your position and your decisions are saved in `compare\review.json` in the `_duplicates` folder of the first folder of the run, and the next launch resumes at the group you left. A group with a promotion or a slot sync (sorted folders) is shown but locked: undo the run to change it. In a group with a frozen image (see [Frozen folders](#frozen-folders)) the frozen copy stays: a click on a moved copy keeps it too. A file that is no longer where the plan says is shown as a grey tile and cannot be chosen.

## Where the files go

Each copy that moves keeps its path relative to the folder that you gave. For example, with `run.bat D:\data`, the file `D:\data\set2\a.jpg` moves to `D:\data_duplicates\set2\a.jpg`, and `D:\data\set2\a.txt`, `D:\data\set2\a.short` and every other file called `a` with another extension move with it. If you give several folders, each one gets its own `_duplicates` folder next to it for its own files, but copies are found across all of them.

The `_duplicates` folder is next to the folder, not inside it, because a trainer that reads all subfolders (Ostris AI Toolkit trains every subfolder whose name does not start with a dot) would train the moved copies again. It holds a `_dataset_tools.json` file that marks it as made by the dataset tools, so no tool of this repository scans it. If a folder of that name exists without the mark and is not empty, the tool stops and asks you to rename it. A drive root has no folder next to it, so give a subfolder. Until 2026-10-11 the folder was `_duplicates` inside the folder; the next run, `--undo`, `compare.bat` or `review.bat` moves it out, and the logs and plans of earlier runs still work. Move a folder and its `_duplicates` folder together, or `--undo` finds no log. The one exception is a copy that moves into a sorted folder, described in [Sorted folders](#sorted-folders).

A name that is already taken in `_duplicates` gets ` (1)`, ` (2)` and so on. The sidecars stay in place if another image with the same name (for example `a.png` next to `a.jpg`) stays in the folder.

A caption file is a file with one of the extensions `.txt`, `.short`, `.caption` or `.json`. The tool copies caption files one extension at a time. If the copy that stays has no `.short`, for example, and a moved copy has one, that `.short` is copied next to the copy that stays and renamed to match: for `b.jpg` that stays and `a.jpg` that moves, `a.short` is copied to `b.short`. If several moved copies have a file of that extension, the one of the best of them is used (same ranking as below, then the oldest file). Other sidecars, such as latent caches, are never copied from one image to another. An existing file is never overwritten. The moved copy keeps all its own files in `_duplicates`.

Each `_duplicates` folder also holds:

| file | content |
|---|---|
| `frozen.json` | only in the `_duplicates` folder of the first folder of a run with `--frozen`: the hashes and scores of the frozen folders, by frozen folder and relative path. See [Frozen folders](#frozen-folders). |
| `hashes.json` | hashes and scores of every image of that folder; a second run reads them and processes only new or changed files. A file that a run moved or copied into a sorted folder is entered there too, so it is not hashed again. |
| `verified.json` | feature-check results, keyed by the content of both images |
| `plan.json` | a `summary` with the counts of the run, then every group: the kept copy, the moved copies with their destinations, the reason, the tier and score of each, the match details, and with sorted folders the role report, the `slots`, the `promote` and `sync` placements, or `review` and `members` for a group nothing moves in |
| `moves.jsonl` | one line per moved file, per copied file (`action: copy`, with a hash), per promoted file (`action: promote`) and per synced slot (`action: copy`); `--undo` reads it |

## Sorted folders

A sorted folder is a curated tree: its subfolders are the categories, and its files and captions are the ones you want to keep. Give it with `--sorted`. The folders without the option are unsorted downloads. All folders still form one pool.

When a copy in an unsorted folder is better than the copy in a sorted folder, the unsorted copy moves into the sorted copy's place: the same folder, the same name, its own extension. The worse sorted copy goes to the sorted folder's `_duplicates`, like any other copy. Better means a larger bucket, or a score at least `--promote-margin` higher in the same bucket, and the two copies must match by hash, not only by features. Equal copies keep the sorted one. The rest of the group, the other unsorted copies, moves to `_duplicates` as usual.

A caption or other sidecar in a sorted folder is never moved, overwritten or edited, except the latent caches of the copy that is replaced (see below). The rules work one extension at a time:

- The sidecars of the slot stay, and the new file takes them over by name. The moved-out copy gets a copy of each of them in `_duplicates`.
- If the new file needs another name, because an image of the same stem stays (for example `1.png` next to the moved-out `1.jpg`), it becomes `1 (1).png`, and `1 (1).txt` is a copy of `1.txt`, `1 (1).short` a copy of `1.short`, and so on.
- If the slot lacks a file of some extension and the new file has one, that file moves with the new file and takes the slot's name.
- If both have a file of the same extension, the sorted file wins. The unsorted file moves to the unsorted folder's `_duplicates`.
- The files `.npz` and `.safetensors` of the replaced sorted copy are latent and text encoder caches of its pixels. They move out with it, so that a trainer does not read them for the new picture. The new file brings its own.

Nothing moves in a group when the unsorted copy and the sorted copy match by features only, so that a border, a crop, a frame or a footer differs. A higher score does not mean a better picture then: on real folders, every such case was a photo of a print or a catalogue page replacing a clean scan. The plan lists such groups with a `review` field, and the summary counts them.

### The same picture in several sorted folders

A sorted tree can hold one picture under several categories, and the copies can differ in quality. The default, `--sorted-copies keep`, keeps every folder's copy and gives each one the best copy of the group. In each folder one slot survives, the best copy in that folder, and a second copy in the same folder moves out as usual. Every surviving slot whose image matches the best copy by hash gets the best copy: the slot's own image moves to `_duplicates`, the best copy is placed under the slot's name, and the slot's sidecars stay, exactly as for a promotion. A slot that lacks a sidecar that the best copy has gets a copy of it. A slot whose image is byte-identical to the best copy is left as it is, and so is a slot whose image matches by features only; the plan says so under `slots`. With `--sorted-copies one` a single slot survives across all sorted folders, the one of the best copy, and the other sorted copies move to `_duplicates` together with their sidecars.

The dry run shows the final name of every file, also the ` (N)` names. `--undo` needs the same `--sorted` arguments as the run.

## Frozen folders

A frozen folder is a reference, for example a cleaned dataset, that new downloads are checked against. Give it with `--frozen`, once per folder, and give the download folders as plain arguments (or with `--sorted`):

```
run.bat D:\data\downloads1 D:\data\downloads2 --frozen D:\data\dataset\part1 --frozen D:\data\dataset\part2 --dry-run
```

The rules:

- A frozen image is never moved, renamed, deleted or written to, and nothing is written in a frozen folder or next to it: no `_duplicates` folder, no `_replacements` folder, no cache, no plan, no copied caption. Every move, copy and file write of the tool and of the review tool checks its path and stops the run before it touches a frozen folder.
- Frozen images are compared with the images of the other folders only. Two frozen images are never compared, so copies inside the frozen folders are neither reported nor touched, and the frozen folders add no pair checks of their own.
- A group of copies that holds a frozen image keeps the frozen image. Every other copy of the group moves out, with all its sidecars, to the `_duplicates` folder of its own folder, as described in [Where the files go](#where-the-files-go). This is so whatever the quality: a download that is larger or sharper than the frozen copy moves out too. The plan then marks the group with `better_than_frozen` (the moved copy is a bucket up, or `--promote-margin` or more higher in the same bucket), and the summary counts such groups, in case you want to upgrade the frozen copy by hand.
- A copy in a `--sorted` folder that is a copy of a frozen image moves out too, with its sidecars. Nothing is promoted or synced in such a group.
- Groups without a frozen image follow the usual rules, and so do copies among the download folders.
- With `--watermark`, the frozen images are not run through the detectors, and no replacement copy is made in a group with a frozen image.
- Any folder can be frozen, also a `_duplicates` folder of an earlier run. A frozen folder cannot be inside a download folder or hold one, and a folder whose `_duplicates` or `_replacements` folder would be a frozen folder is refused.

The hashes and scores of the frozen images are cached in `frozen.json`, in the `_duplicates` folder of the first download folder of the run, keyed by frozen folder and relative path. The next run reads it from the `_duplicates` folder of every download folder of that run, so only new or changed frozen images are hashed again, also when the download folders come in another order. The feature check results of pairs of a frozen and a download image are kept in the download folder's `verified.json`, as usual.

In `plan.json`, a group with a frozen image has `"roles": "frozen"`, its kept copy has `"role": "frozen"`, other frozen images of the group are listed under `frozen`, and every moved copy that matches a frozen image directly names it under `matches_frozen`. `plan.json` lists the frozen folders under `frozen_folders`. `--undo` needs only the download folders and the `--sorted` folders of the run; the `--frozen` folders can be given too and are ignored.

In the review tool a group with a frozen image shows a note. The frozen copy cannot be replaced: a click on a moved copy chooses it to be kept too, so it returns to its place and the frozen copy stays.

## Watermarks

The score does not see a watermark, so without help a large watermarked download beats a smaller clean copy, and with `--sorted` it replaces the clean copy in the collection. `--watermark` runs the detectors of the [watermark](../watermark/README.md) tool on the copies of every group, after scoring, and lets the result decide.

Two detectors run by default: `dino3`, the DINOv3-YOLOv12 model the watermark tool paints with, and `yolo11x`, the same author's YOLO11x fine-tune. The strongest detection of either counts. `--watermark-detector dino3` or `yolo11x` uses one of them alone. The two differ in what they see, measured at confidence 0.3 on 2,101 Telegram photos with caption watermarks, 128 with an emblem badge and 1,027 curated images: `dino3` finds 75% of the captions, 14% of the badges and flags 16.5% of the curated images; `yolo11x` finds 79% and 51% and flags 19.3%, its extra flags being objects such as car fronts, lanterns and tins, and it misses the RIA Novosti stamp; both together find 85% and 57% and flag 23.7%. The badge hits of `yolo11x` shrink away with the image, 19% of them split at 512 px, where captions hold.

Every copy gets one of three classes from its strongest detection: watermarked at `--watermark-conf` (0.3) or more, clean below `--watermark-clean` (0.1), uncertain in between. The rules act only between a clearly watermarked and a clearly clean copy. A group without such a pair follows the usual rules, so an uncertain copy never decides, and neither does a copy the detector did not see.

- In a group with a watermarked and a clean copy, the watermarked copies step aside whatever their bucket and score, and the best of the rest stays. A clean 512 copy beats a watermarked 1024 copy.
- A watermarked copy from an unsorted folder never replaces a clean copy in a sorted folder.
- A clean unsorted copy replaces a watermarked sorted copy when it reaches a larger bucket, or the same bucket with a score not more than `--promote-margin` below. The margin is a tolerance here, not a requirement. A clean copy from a smaller bucket, or more than the margin worse, goes to the review list, and nothing moves in that group.
- The framing guard is unchanged: a clean copy that matches the sorted copy by features only goes to the review list. Heavy watermarks often break the hash match, so expect such groups there.

A watermarked copy that is much better than the copy that stays, a bucket up or `--promote-margin` or more higher in the same bucket, is not only moved to `_duplicates`. A copy of it also goes to `<folder>_replacements` next to the folder of the copy it would replace, under that copy's relative path, stem and extension, with copies of that copy's sidecars (or of the watermarked copy's own, for the extensions the first has none of), without the latent caches, because the file is meant to be changed. When the formats differ, the copy is converted to the target's format: JPEG at quality 97 without chroma subsampling, PNG lossless. Run the watermark tool on that folder and copy the cleaned files over the originals; the names match, so nothing sits next to anything. `replacements.json` in the folder lists for each file which file it replaces, the match kind, the detection confidence and why it qualified. A replacement that matched by features only may differ in framing, so look at it before you copy it over. The folder carries no `_dataset_tools.json` mark, because the watermark tool refuses a marked folder; no tool of this repository scans it unless you give it. `--undo` removes the replacement copies it wrote, unless their bytes changed since, and removes the folder when it is empty.

The detections go into `hashes.json` next to the hashes and scores, per detector, with every box and its confidence down to 0.01, so a run with other thresholds or another detector choice reuses them; a detector that is missing from an entry is run alone and added. A run without `--watermark` keeps them and ignores them. The plan shows the class and the confidence of every copy, and the summary counts the groups that hold a watermarked and a clean copy, the groups in which the watermark decided against the better copy, and the replacement copies. `compare.bat` and `review.bat` show the class next to the score.

The detectors live in `watermark\models`; a missing one is downloaded there on first use, and the watermark tool's `install.bat` fetches both. They run on the GPU, one image at a time, only on the images that have a copy, about 15 images per second for the pair. `--watermark` needs the watermark tool's dependencies (torch, ultralytics, transformers) in the shared `venv`; without them the run stops at once and points to `install.bat` in the watermark folder.

The thresholds were set on the same three sets. Faint grey corner captions get no box from either detector on about one photo in seven, and those copies fall back to the usual rules. Printed text in the picture, on posters, postcards and documents, scores between 0.2 and 0.85 too, but it is in every copy of the picture and cancels inside a group. A captioned photo downscaled to 768 px keeps its confidence; at 512 px a single threshold of 0.3 split 7% of the pairs, big copy flagged and small copy not, the two thresholds split 1.3%, and 0.2% at 768 px. The YOLOv11 fallback detector of the watermark tool scored 55% on the captions and is not used.

## How it decides

### Which images are copies

1. **Identical files** (same SHA-256) are always copies.
2. **Hashes.** Each image gets a pHash and a dHash (64 bits each), computed on the image after EXIF rotation. Two images are copies when the pHash distance is 14 or less and the dHash distance 16 or less, or when the pHash distance is 16 or less and the dHash distance 8 or less.
3. **Feature check** (`loose` only). Hashes see the whole image, so a border, a caption strip or a wall around the picture moves them far apart. The tool therefore also takes, for each image, its 30 nearest images within a pHash and dHash distance of 22, and compares them with ORB keypoints. A pair is a copy when at least 40 keypoint matches agree on one geometric transform (RANSAC homography) and cover at least 36% of both images.
4. **Centre check.** The transform must also make the centres agree: one image is warped onto the other, and the centres must correlate at 0.5 or more. This rejects shop mock-ups that put different pictures into the same frame or onto the same wall: there, the matches lie on the template, and the centres show different pictures. The check also applies to hash matches. A hash match for which the feature check finds no shared geometry at all is rejected as well, because two pictures that hash alike but share no keypoints are two different pictures. On a set of 2,000 downloaded posters all nine such pairs were different images, for example different state emblems printed on one card template. The price is that in `loose` mode a copy in which fewer than 10 keypoints can be found matches only when the files are identical. The run reports how many hash matches the feature check vetoed, and why.
5. **Never matched:** a colour image and a black-and-white, sepia or toned copy of it count as different images. Near-uniform images (blank pages, plain backgrounds) and animated files match only when the files are identical.
6. **Groups.** All images connected through matches form one group, also when two of them match only through a third. One copy stays, all others move.

The thresholds were calibrated on 690 downloaded posters and photos, with every borderline pair checked by eye. On that set, true copies had a centre correlation of 0.74 or more, and template false matches 0.27 or less. Synthetic watermarks (corner labels, centre text, diagonal stock-site text) all still matched; a mirrored copy never matched.

### Which copy stays

Quality is measured the k2prep way: each copy is cropped and resized to the bucket it would get in training (512, 768 or 1024, musubi-tuner buckets, up to 1.15x upscale allowed), and the result is scored for detail and for surviving JPEG block artifacts. A copy too small for 512 is scored at its own size. The code is a copy of k2prep's two-pass scoring.

1. The copy that reaches the largest bucket stays.
2. In the same bucket, the higher score stays.
3. Exception: a copy from a smaller bucket stays if it scores 3 or more points higher than the larger copy. A badly compressed large copy then loses to a clean smaller one.
4. Scores less than 0.1 apart count as equal. Then a copy in a sorted folder stays; then the copy with a caption file; if both or neither have one, the oldest file (modification time) stays; then the first folder on the command line, then the first path in alphabetical order.
5. With sorted folders, a copy from an unsorted folder replaces a copy in a sorted folder only when it reaches a larger bucket or scores `--promote-margin` higher in the same bucket, and only on a hash match. Otherwise the sorted copy stays although the unsorted copy scored higher. The margin was set on a real collection: below 1.0, the same-bucket differences were resolution steps inside the 1024 bucket, which the bucketed score cannot see.
6. With `--watermark`, a clean copy stays over a watermarked one before any of the above, and a clean unsorted copy replaces a watermarked sorted copy unless it is a bucket down or more than the margin worse. See [Watermarks](#watermarks).

A caption does not make a copy win: quality decides. The caption files are copied instead, as described in [Where the files go](#where-the-files-go).

## Speed

On 11,561 photos with 67,108 candidate pairs, 23 worker processes: hashing 15 seconds, feature extraction 23 seconds, pair check 161 seconds on the CPU, scoring 1 second. With `--gpu` the pair check takes 12 seconds: 5 seconds of descriptor matching on the GPU and 7 seconds of RANSAC and centre checks in the workers, with results identical to the CPU path on every pair. Without a GPU the pair check is the slow part: descriptor matching costs about 16 ms per pair on one core, so the time grows with the number of candidate pairs, at most 30 per image. Features are extracted once per image and shared with the workers through memory-mapped files, and the centre check runs only for pairs that can still become a match. A second run reads the hashes, the feature checks and the scores from the JSON files and only processes new or changed images.

## Limits

- Two different works that share the same central photo, for example two photomontage posters built on one photograph, can match.
- A mirrored copy does not match. A copy cropped by 10% or more on each side is not caught by the hashes. It matches only through the feature check, and only if it is still among the 30 nearest hash candidates of the other copy.
- A watermarked copy matches the clean copy, but the score does not see the watermark. Without `--watermark`, the larger copy stays even when it is the watermarked one. With it, the detector misses faint corner text and emblem badges, and those copies are judged by the score alone.
- The tool reads image content only. It does not compare captions.
- A photo of a print, or a catalogue page with a printed footer, is told apart from a clean scan only when the hashes disagree and the feature check has to decide. When the hashes agree, the score decides, and the footer comes along into a sorted folder.
- Moving files breaks references to them, for example in the `metadata.csv` of the image search downloader. A promotion into a sorted folder keeps the sorted name, so references into the sorted folder keep working.
