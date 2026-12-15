# Dataset tools

Tools that prepare image datasets for LoRA and fine-tune training, mainly with [Ostris AI Toolkit](https://github.com/ostris/ai-toolkit) and [musubi-tuner](https://github.com/kohya-ss/musubi-tuner). Each tool is in its own folder with its own README.

| folder | what it does |
|---|---|
| [face_masks](face_masks/README.md) | Makes per-image loss masks that hide faces from training, in a `_controls` folder next to the images (AI Toolkit's `mask_path`; AI Toolkit never trains that folder as images), and cuts close-up face crops sorted into 512, 768 and 1024 buckets into `<folder>_faces` next to the folder. |
| [telegram_dataset](telegram_dataset/README.md) | Turns the photos of a Telegram channel export into images with clean one-line captions. |
| [taggui_captioning](taggui_captioning/README.md) | A TagGUI prompt that turns a photo and its editor's caption into an English text-to-image prompt, with the TagGUI settings it needs. |
| [ddg_images](ddg_images/README.md) | Downloads the image results of Bing, DuckDuckGo, SearXNG or Yandex searches, page by page, into one folder or one subfolder per subject, removes duplicates, logs every image to a CSV file and resumes a stopped run. |
| [duck](duck/README.md) | Searches three public image-caption datasets, COYO-700M, coyo-hd-11m-llavanext and PixelProse, by caption terms and by size, aesthetic, watermark and face filters, with DuckDB over the Parquet files their authors publish (no index, no upload), and writes a CSV; `download.bat` fetches the images with img2dataset, each with its caption as a `.txt` next to it. One `run.bat --dataset <name>` for all three, a `duck.conf` for the dataset folders, and a spec file per dataset to add another. |
| [pastvu](pastvu/README.md) | Downloads historic photographs from PastVu by region and years (aliases for the countries, regions and cities of the former Soviet Union in its conf file) and prepares each one while it downloads: cuts PastVu's grey band and scanned borders losslessly, paints out watermarks and printed captions, sorts the image into the categories of a classify samples folder, and writes it with a one-line caption of its facts (title, years, place, description) into numbered folders of at most 5,000 images. All models stay on the GPU and the pixels in memory; one store per base folder keeps the records and embeddings, lets a stopped run continue and never downloads a photo twice. `reclassify` sorts a download again with new samples; `export` writes the records as JSON Lines or Parquet. |
| [vk_dataset](vk_dataset/README.md) | Downloads the photos of public VK groups, whole albums and selected wall posts, at full size with their cleaned captions (for wall photos the text of the post) as `.txt`, a manifest per group and a ledger of the API calls against VK's monthly quota; a rerun lists only what is missing. Before that it finds groups by name and samples a dozen photos of each with a contact sheet, for the choice of groups. |
| [deduplicate](deduplicate/README.md) | Finds copies of the same picture across folders (hashes plus a feature check for crops, borders and mock-ups) and moves the worse copies, with their captions, to a `<folder>_duplicates` folder next to each folder; a kept copy without a caption gets a copy of one. A curated collection given with `--sorted` receives the better copies from raw folders under its own names and keeps its captions. `compare.bat` shows which files were judged copies of which, side by side, for a check by eye; `review.bat` (or `--review` after a run) opens the groups full screen and lets you change the kept copy with a click. `--undo` puts everything back, including review changes. `--gpu` matches the image features on the GPU when torch is in the shared venv, which cuts the slow stage from minutes to seconds on large sets. `--watermark` runs the watermark tool's two detectors on the copies: a clean copy stays over a watermarked one whatever their size, a clean copy replaces a watermarked one in the collection, and the better copies that carry a watermark are collected in `<folder>_replacements` under the names they would replace, to clean with the watermark tool and copy over. |
| [reframe](reframe/README.md) | Crops photos of people to the subject (one person or a group, without passers-by) in a [k2prep](k2prep/README.md) aspect ratio; lossless for JPEG, and with `--resize` straight into k2prep buckets, for Ostris AI Toolkit (`--ostris`) or musubi-tuner (`--musubi`). |
| [classify](classify/README.md) | Sorts a dataset into category folders from a folder of hand-sorted examples per category: every image is embedded once with SigLIP 2, a classifier is trained on the examples, and each image is copied with its caption into its category folder, or into `_unsure` when the classifier is not confident. A dry run writes a report with a confusion matrix, a confidence histogram and contact sheets; `--undo` puts everything back. |
| [judge](judge/README.md) | Keeps the images of a folder that meet a condition stated in words and moves the rest, with every file of their name, to `<folder>_rejected`: a local LLM reads the captions, SigLIP 2 scores every image against prompts made from the condition, and a local vision model looks only at the doubtful band, at most a set number of images. `verdicts.csv` keeps every layer's result; `--undo` puts everything back. |
| [remove_borders](remove_borders/README.md) | Finds images with borders (light and dark frames, thin lines, slanted frames of rotated scans, banners with text at the bottom or top) and cuts the borders off in place; lossless for JPEG, exact for PNG and other lossless formats, lossy formats become PNG. Originals and captions go to the backup folder `<dataset>_backup` next to the dataset first, an image too small after its crop moves there instead, and `--undo` puts everything back. A dry run writes a report and contact sheets with the cut lines magnified. |
| [watermark](watermark/README.md) | Finds watermarks with a YOLO detector (a YOLOv12 with a DINOv3 backbone, or the YOLOv11 fallback) and paints them out with LaMa in a window of context around each, or with `--trim` cuts the largest watermark-free rectangle out instead, losslessly for JPEG; `--adaptive-trim` cuts off the watermarks at the border and paints the ones further in. The output goes to `<folder>_watermark_removed` next to the dataset with the captions; `--dry-run` writes a report and previews of the masks. |
| [pipeline](pipeline/README.md) | Runs remove_borders, watermark, reframe, jpeg_cleanup and face_masks over a dataset image by image from a job file: each image is decoded once, the crop boxes are composed into one on the JPEG block grid, the watermarks inside it are painted, the quality is restored, and the image is written once (a lossless crop of the file when no stage touched the pixels), then its face mask. In place with backups, a log and `--undo`, or into a new folder. One JSON line per image on stdout, for a GUI to drive it. |
| [flatten_dataset](flatten_dataset/README.md) | Moves the images and captions of all subfolders into the dataset folder under normalised names (`<folder>__<subfolder>-datasetNNNNNN.ext`: transliterated, no spaces, at most 80 characters), always an image and its caption together. `--undo` puts every file back from the manifest in `_flatten_dataset`. |
| [normalize](normalize/README.md) | Downscales every image of a dataset tree whose area is over `<pixels>`² (2048 means at most 2048 x 2048 pixels) to that area, in place, keeping its aspect ratio, and brings the images to one format: by default `.jpg` of quality 97, with images in other formats re-encoded and their originals deleted; `--format png` or `--format original` instead. Asks before it starts; captions keep their images, as the stems do not change. With `-o <folder>` it writes a normalized copy with the captions to that folder instead and leaves the source as it is. |
| [jpeg_cleanup](jpeg_cleanup/README.md) | Finds heavily compressed images with the FBCNN quality predictor, which also sees through re-saves. `extract.bat` copies the poor images with their captions into one folder per quality band (`60`, `70`, `80`, `85`), outside the dataset, so the threshold for the cleanup can be chosen by eye. `run.bat` restores the images under the threshold with FBCNN and replaces only those whose restoration removes enough of the artifacts, with the originals and captions in the backup folder `<dataset>_backup` next to the dataset; `--dry-run` writes a report and before/after contact sheets instead, and `--undo` puts everything back. |
| [extract_keywords](extract_keywords/README.md) | Moves the images whose captions contain any of the keywords (or all of them, joined by `AND`) with their captions out of a dataset into `<dataset>_<first keyword>` next to it, in the same subfolders: one concept for its own training, or every image whose caption mentions a watermark. `--undo` moves them back. |
| [rebalance_medium](rebalance_medium/README.md) | For captions that all open with their medium (`A color photograph ...`, `A black-and-white photograph ...`): moves a random share of the colour and black-and-white images (by default 30 % of the captions, 60 % of them colour, at most half of either class) into `<dataset>_media-rebalanced` next to the dataset, with the medium word removed from their captions, so the model learns what a prompt without a medium means. Made for an AI Toolkit run in progress: the latent caches move with the images, the original captions and text-embedding caches are kept in `<dataset>_rebalance_backup`. A dry run by default, `--apply` moves, `--undo` puts everything back. `extract_media.bat` moves every image whose caption contains a keyword, with all its files, masks and both AI Toolkit caches, into `<dataset>_<keyword>`, with the same dry run, `--apply` and `--undo`. |
| [recaption_json](recaption_json/README.md) | Writes a second caption next to every captioned image, `<stem>.short`: one short prompt in the form users type, made from the long `.txt` caption by a local LLM through an OpenAI-compatible endpoint, in English, in three styles (trailing tags, tag list, plain phrase) chosen per image; a short prompt only describes the picture, never asks for it. Each short prompt is checked for length, era, color mode, concept names and request wording and asked for again with the reason when it fails; ten captions go in one request. A rerun continues where the last one stopped. AI Toolkit trains both with two dataset entries on the same folder (`caption_ext: txt` and `caption_ext: short`). |
| [move_alone](move_alone/move_alone.bat) | Moves the images that have no caption (no `.txt`, `.short`, `.caption` or `.json` file with the same name) into a `single_files` subfolder, with every other file of their name, to caption them or leave them out. Copy `move_alone.bat` into the dataset folder and run it there; it handles that folder only, not its subfolders. |
| [scripts](scripts) | Small single-file scripts, run from the dataset folder or given it as an argument. `extract_uncaptioned_images.py` moves the images without a caption (`.txt`, `.short`, `.caption`, or a `.json` with a `"caption"` key) from all subfolders into `<folder>_uncaptioned` next to the folder, in the same subfolders, with every other file of their name, so only those need captioning; `--restore` moves them back with their new captions. `clean_orphaned_txt.py` deletes the `.txt`, `.short`, `.caption` and `.json` captions that have no image; a `.json` without a `"caption"` key (a manifest, metadata) is never deleted. `follow_moved_images.py` is for hand curation in Explorer: it moves the captions (`.txt`, `.short`, `.medium`, `.caption`, `.json`) left behind by a moved image to the folder the image is in now, and deletes those of a deleted image, after one scan of the whole tree. `extract_json.py` writes the `long`, `short` and `medium` captions of the JSON captions into `.txt`, `.short` and `.caption` files next to them, keeps existing files unless `--overwrite` is given, and skips a `.json` without those fields. `move_small.py` moves the images with fewer pixels than 512 x 512 (`--min` sets the side), with every file of their name and their `_controls` mask, into `<folder>_backup` next to the folder, in the same subfolders, and never writes over a file there. All five take `--dry-run`. |
| [k2prep](k2prep/README.md) | Builds a training set for Ostris AI Toolkit (`--ostris`) or the musubi-tuner Krea 2 trainer (`--musubi`) from a folder of mixed photos: each image that passes a quality score is cropped and resized onto that trainer's exact bucket sizes, on one of 7 aspect ratios in 3 resolution tiers (1024, 768, 512), so the trainer uses it with no second resize or crop. Buckets too small for a batch are merged into their nearest neighbour, and the result goes to `_prep_<folder>` next to the folder (or `--out`) with its captions, plus a `dataset.toml` for musubi. `--by-tier` gives one folder per tier (`_1024` to `_256`), each holding the whole source tree, as AI Toolkit wants a tree of datasets. The source folder is not changed. `--report` is a dry run; `--sort` files the originals into quality folders instead, and `--copy-to` copies the best originals of a tree into another folder, tier first with `--by-tier`. `cleanup.bat` moves undersized images out of a folder. |

## Workflow

The stages of a dataset and the tools that come in at each of them. Tools marked (*) are in separate repositories: [taggui](https://github.com/aoleg/taggui) and [krea-2-merge-tool](https://github.com/aoleg/krea-2-merge-tool).

```
 1. COLLECT  (side by side)
  ____________________    ____________________    ____________________
 | telegram_dataset   |  | ddg_images         |  | duck               |
 |   Telegram channel |  |   Bing / DDG /     |  |   caption search of|
 |   export -> photos,|  |   SearXNG image    |  |   COYO, coyo-hd-11m|
 |   one-line captions|  |   search results,  |  |   and PixelProse ->|
 |                    |  |   CSV log          |  |   images + captions|
 |____________________|  |____________________|  |____________________|
            |                       |                       |
            +-----------------------+-----------------------+
            |   __________________________________________________
            |  | pastvu    PastVu photos by region and years, with   |
            |  |           borders cut, watermarks painted, sorted   |
            |  |           into classify categories, captions of     |
            |  |           their facts (stages 2 to 4 done per image)|
            |  |__________________________________________________|
            |                       |
            |   __________________________________________________
            |  | vk_dataset VK group albums and wall posts, full  |
            |  |            size, the post text as the caption, a |
            |  |            manifest per group and a ledger of    |
            |  |            the API calls                         |
            |  |__________________________________________________|
            |                       |
            +-----------------------+
                                    v
 2. GATHER  (in this order)
  __________________________________________________________________
 | deduplicate               moves worse copies of a picture aside, |
 |                           across folders, into a curated set     |
 | flatten_dataset           all subfolders -> one folder           |
 | normalize                 downscales images over N^2 pixels to   |
 |                           that area, one format (.jpg), in place |
 |__________________________________________________________________|
                                    |
                                    v
 3. SORT AND SELECT  (cleanup.bat and judge first, they move files;
                      the rest only copy, so they can run side by side)
  __________________________________________________________________
 | k2prep cleanup.bat        moves images too small to train on out |
 | judge                     moves images that miss a condition in  |
 |                           words aside: captions, SigLIP 2 and a  |
 |                           vision model on the doubtful band      |
 | classify                  sorts into category folders, learned   |
 |                           from a few hand-sorted examples        |
 | k2prep --sort             files the originals by quality tier    |
 | jpeg_cleanup extract.bat  copies badly compressed JPEGs by       |
 |                           quality band, to pick a threshold      |
 |__________________________________________________________________|
                                    |
                                    v
 4. REPAIR  (pipeline runs them all in one pass, image by image,       <-+
             or one at a time in this order)                           |
  __________________________________________________________________   |
 | pipeline                  remove_borders, watermark, reframe,    |  |
 |                           jpeg_cleanup and face_masks in one     |  |
 |                           pass from a job file: decoded once,    |  |
 |                           one composed crop, written once        |  |
 | remove_borders            cuts off frames, lines, text banners   |  |
 | watermark                 finds watermarks, paints them out or   |  |
 |                           trims them off                         |  |
 | reframe                   crops photos of people to the subject; |  |
 |                           with --resize it also does the k2prep  |  |
 |                           step of stage 6, so skip k2prep then   |  |
 | jpeg_cleanup run.bat      fixes compression artefacts in         |  |
 |                           severely damaged JPEGs                 |  |
 |__________________________________________________________________|  |
                                    |                                  |
                                    v                                  |
 5. CAPTION  (in this order)                                           |
  __________________________________________________________________   |
 | taggui (*)                writes the captions with a vision      |  |
 |   + taggui_captioning     model; the prompt turns a photo and    |  |
 |                           its editor's caption into a prompt     |  |
 | move_alone                parks images still without a caption   |  |
 | extract_uncaptioned_images (scripts)                             |  |
 |                           the same for a whole tree, into        |  |
 |                           <folder>_uncaptioned; --restore puts   |  |
 |                           them back                              |  |
 | extract_keywords          moves images out by caption keyword:   |  |
 |                           a concept to train apart, or           |  |
 |                           "watermark" back to watermark         |--+
 | strip_watermark_sentence  cuts the watermark sentence out of     |
 |                           the captions                           |
 |__________________________________________________________________|
                                    |
                                    v
 6. BUILD  (in this order)
  __________________________________________________________________
 | k2prep                    crops and resizes onto 7 ratios in 3   |
 |                           resolution tiers, drops images under   |
 |                           a quality threshold, merges small      |
 |                           buckets; for AI Toolkit and musubi,    |
 |                           with a dataset.toml for musubi         |
 | face_masks                loss masks that hide faces, made on    |
 |                           the final images (AI Toolkit)          |
 |   + extract.bat           face crops in 512/768/1024 buckets,    |
 |                           for a separate face dataset            |
 |__________________________________________________________________|
                                    |
                                    v
 7. TRAIN  (AI Toolkit, musubi-tuner)
  __________________________________________________________________
 | rebalance_medium          drops the medium from the captions of  |
 |                           a share of the photos, in a sibling    |
 |                           dataset; AI Toolkit's caches kept      |
 |__________________________________________________________________|
                                    |
                                    v
 8. MERGE
  __________________________________________________________________
 | krea-2-merge-tool (*)     merges the trained Krea 2 LoRAs and    |
 |                           checkpoints into one model             |
 |__________________________________________________________________|

 (*) separate repository: aoleg/taggui,
     aoleg/krea-2-merge-tool
```

## The backup folder

remove_borders, jpeg_cleanup, watermark and the pipeline keep the untouched originals of the images they change, their captions, and their own logs, caches, reports and contact sheets in one folder next to the dataset (reframe keeps its detection cache, plan and previews there too): `<dataset>_backup`, with the same relative paths as in the dataset. The folder is shared: each image has one backup, the original from before the first tool changed it, and it is never overwritten. Each tool's `--undo` reads its own log in `<dataset>_backup\_<tool>\`.

The backup is outside the dataset because a trainer must not see it. Ostris AI Toolkit trains on every image under the dataset folder, in every subfolder whose name does not start with `.`, so originals, contact sheets and previews inside the dataset would be trained next to the edited images. musubi-tuner reads only the images directly in its `image_directory`.

Until 2026-10-11 the backup was the `_backup` folder inside the dataset. The next run, dry run or undo of any of these tools moves that folder to `<dataset>_backup`, so old backups and old undo logs keep working. If both folders exist, the files are moved one by one, and a file that differs from the one already in `<dataset>_backup` stays in `_backup` with a warning. Check for such a folder before you train.

The backup folder holds a file `_dataset_tools.json` that marks it. A folder named `<dataset>_backup` without that file belongs to someone else: the tools stop and write nothing into it. The tools skip a marked folder when they scan, whatever its name.

Two things to know:

- Run the tools on the folder that you train from, or on a folder that contains it. A run on a subfolder of a training folder puts `<subfolder>_backup` inside the training folder, where AI Toolkit trains on it.
- Move or rename the dataset and its `<dataset>_backup` together. When the backup is not next to the dataset under that name, `--undo` finds no run.

## Output folders

No tool writes into the dataset folder anything that a trainer must not train, for the same reason as the backup. The output folders are next to the dataset:

| folder | tool | holds |
|---|---|---|
| `<dataset>_backup` | remove_borders, jpeg_cleanup, watermark, pipeline, reframe | originals, logs, caches, previews; see [The backup folder](#the-backup-folder) |
| `<dataset>_duplicates` | deduplicate | the worse copies with their captions, the plan, the caches and the undo log |
| `<dataset>_replacements` | deduplicate (`--watermark`) | better copies that carry a watermark, under the names of the files they would replace, with their captions and a manifest: to clean with the watermark tool and copy over. Not marked, because the watermark tool refuses a marked folder; no tool scans it unless it is given |
| `_prep_<dataset>` | k2prep | the training set, its reports, its caches and `dataset.toml`; `--out` names another folder |
| `<dataset>_reframed` | reframe | the reframed copy of the dataset, to caption and train as a dataset of its own |
| `<dataset>_faces` | face_masks (`extract.bat`) | the face crops, a separate face dataset |
| `<dataset>_uncaptioned` | scripts/extract_uncaptioned_images.py | the images that wait for a caption |
| `<dataset>_rejected` | judge | the images that miss the condition, with their captions, and in `_judge` the verdicts, the prompts, the undo log and the contact sheets |
| `<dataset>_classified` | classify | the category folders; train the category folders, not the whole folder |
| `<dataset>_watermark_removed`, `<dataset>_jpeg_extract`, `<dataset>_media-rebalanced`, `_<dataset>` | watermark, jpeg_cleanup, rebalance_medium, k2prep's `cleanup.bat` | see their READMEs |

`<dataset>_backup`, `<dataset>_duplicates` and `_prep_<dataset>` hold the `_dataset_tools.json` mark, so the tools never scan them; a folder of one of these names without the mark stops the tool. The other folders are datasets in their own right and have no mark.

The face masks are the one exception, and they stay next to their images: the mask of `<dir>\<name>.<ext>` is `<dir>\_controls\<name>.png`, or a `.jpg`, `.jpeg` or `.webp` of that name; AI Toolkit reads the first of `.jpg`, `.jpeg`, `.png`, `.webp` that exists, and the tools write and crop that same file. AI Toolkit never trains a file whose folder is named `_controls`, because it keeps its own control images there (since its commit 96ba2fd of 2025-04-09), and its `mask_path` finds a mask by the image name, so `mask_path: <dataset>\_controls` reads them.

Until 2026-10-11 these folders were inside the dataset: `_duplicates`, `_prep`, `_reframed`, `faces`, `_uncaptioned`, and `masks` for the face masks, which AI Toolkit trained as images. The next run of the tool that owns a folder moves it out (or renames `masks` to `_controls`), and the undo logs and manifests of earlier runs still work. Before that, the tools still skip these names when they scan.

## Install

All tools share one virtual environment: the `venv` folder in the repository root, next to the tool folders. It needs Python 3.10 or newer on Windows; it was last built and tested with Python 3.13. To install a tool, run the `install.bat` in its folder. It creates the shared `venv` when it is missing and installs only that tool's dependencies into it, so a tool that needs no GPU never pulls torch in. Install the tools you need, in any order; running an `install.bat` again installs what is missing. Every `run.bat` uses the shared `venv`.

| tool | needs |
|---|---|
| `telegram_dataset`, `taggui_captioning`, `flatten_dataset`, `extract_keywords`, `rebalance_medium` | Python only, nothing to install |
| `move_alone` | nothing, it is a batch file |
| `scripts` | Python only, nothing to install |
| `ddg_images` | the `ddgs` package for the Bing and DuckDuckGo backends; the SearXNG and Yandex backends need nothing |
| `duck` | DuckDB, img2dataset (installed from GitHub, so git must be on PATH) and huggingface_hub; runs on the CPU. The datasets themselves are downloaded separately, 9 to 126 GB each; see [its README](duck/README.md) |
| `normalize` | Pillow and pillow-heif; runs on the CPU |
| `deduplicate` | Pillow, numpy, imagehash, OpenCV; runs on the CPU. With `--gpu` it uses the torch of the GPU tools when one of them is installed, and falls back to the CPU otherwise. With `--watermark` it needs the watermark tool installed, for its detector and torch. |
| `remove_borders` | Pillow, numpy, jpeglib, OpenCV; runs on the CPU |
| `k2prep` | Pillow, numpy, tqdm; runs on the CPU. `--sort --vl` also asks a local vision model server (llama.cpp, koboldcpp or LM Studio), set in `.env` |
| `face_masks`, `reframe`, `classify`, `jpeg_cleanup`, `watermark` | a CUDA GPU; their `install.bat` installs torch from the PyTorch CUDA index and downloads their models, after which they run offline |
| `pipeline` | the five tools it runs, installed by their `install.bat` |
| `vk_dataset` | `requests`; runs on the CPU. Its `install.bat` needs the shared `venv` that another tool's `install.bat` creates, and makes `vkds.conf` |
| `judge` | what classify installs (torch, transformers) and classify's SigLIP 2 model, which its `install.bat` checks; a CUDA GPU for `--images`; the captions and the vision model need a local OpenAI-compatible model server such as Ollama |

The `install.bat` in the repository root runs the `install.bat` of every tool in this table that has one, one after the other: remove_borders, reframe, jpeg_cleanup, face_masks and watermark first, then deduplicate, k2prep, ddg_images, classify, duck, pastvu, normalize, vk_dataset and judge. Use it to set up everything at once, or run the `install.bat` of single tools.

When a tool's installation fails, the root `install.bat` runs it once more without the Hugging Face Xet transfer, because some networks block its download servers, and keeps the Xet transfer off for the tools after it. reframe and face_masks finish without the face model `face_yolov8m.pt` when it cannot be downloaded; the root `install.bat` then ends with a warning that tells you where to put it by hand.

The GPU tools install the same torch build, so they share it in the `venv`.

MIT License.
