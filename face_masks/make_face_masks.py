#!/usr/bin/env python3
"""
Generate ai-toolkit loss masks that suppress faces.

For every image in IMG_DIR and its subfolders, writes <same basename>.png:
into the _controls folder next to the image (set mask_path to that folder),
or, with MASK_DIR, into MASK_DIR/<the image's subfolder of IMG_DIR>:
  white (255) everywhere  -> full loss
  black (0) over faces    -> loss scaled to dataset mask_min_value
Faces are covered by a soft-edged ellipse grown by --grow around the detected box.
With --invert the colours swap: only the faces are trained, the rest is masked.

Detector: YOLOv8 face model from the adetailer repo (Bingsu/adetailer on HF).
Install:  pip install ultralytics huggingface_hub pillow numpy
Usage:    python make_face_masks.py <img_dir> [<mask_dir>] [--grow 1.35] [--feather 12]
          [--conf 0.3] [--model face_yolov8m.pt] [--include-hair] [--invert] [--preview <dir>]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
# The default mask folder, inside the image folder. AI Toolkit trains every
# image under a dataset folder, except the files in a folder named _controls
# (where it keeps the control images it makes; skipped since its 96ba2fd,
# 2025-04-09), so masks there are not trained as images. Until 2026-10-11 the
# default was masks, which AI Toolkit trains; such a folder is renamed.
MASKS_DIRNAME = "_controls"
OLD_MASKS_DIRNAME = "masks"
# A mask may be any of these. AI Toolkit's mask_path takes the first one that
# exists for the image's name, in this order, so <name>.jpg shadows <name>.png:
# a new mask goes over the one AI Toolkit reads, in that file's format.
MASK_EXTS = (".jpg", ".jpeg", ".png", ".webp")
MASK_JPEG_QUALITY = 95
MODEL_REPO = "Bingsu/adetailer"
DEFAULT_MODEL = "face_yolov8m.pt"
# A model file put into one of these folders is used before the Hugging Face
# cache. reframe keeps its copy of the same face model in its models folder.
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIRS = (os.path.join(HERE, "models"),
               os.path.join(os.path.dirname(HERE), "reframe", "models"))


def fetch_model(name: str) -> str:
    """Local path of the model, downloaded into the Hugging Face cache the first time.

    A plain hf_hub_download asks the Hub for the latest revision on every call,
    even when the file is cached, so the models folders and the cache are
    tried first with the network off.
    """
    for folder in MODELS_DIRS:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import LocalEntryNotFoundError

    try:
        return hf_hub_download(MODEL_REPO, name, local_files_only=True)
    except LocalEntryNotFoundError:
        print(f"downloading {name} from {MODEL_REPO}", flush=True)
        try:
            return hf_hub_download(MODEL_REPO, name)
        except Exception as e:
            raise RuntimeError(
                f"download of {name} failed: {e}\n\n"
                f"Download it with a browser from\n"
                f"  https://huggingface.co/{MODEL_REPO}/resolve/main/{name}\n"
                f"and put it into\n  {MODELS_DIRS[0]}") from e


def install_check() -> int:
    """install.bat: fetch the default model and load it once.

    Returns 3 when only the download failed; install.bat then retries it
    without the Xet transfer and finishes with a warning.
    """
    try:
        print(fetch_model(DEFAULT_MODEL), flush=True)
    except RuntimeError as e:
        print(f"\n[ERROR] {e}\n", file=sys.stderr)
        return 3
    load_model(DEFAULT_MODEL)
    print("model loads OK")
    return 0


def load_model(name: str):
    path = fetch_model(name)
    # Must be set before ultralytics is imported: it skips the DNS online check
    # at import time, and with it the usage analytics that ultralytics sends
    # when it thinks it is online. Inference needs no network.
    os.environ.setdefault("YOLO_OFFLINE", "1")
    from ultralytics import YOLO

    return YOLO(path)


def face_boxes(model, img: Image.Image, conf: float):
    res = model.predict(img, conf=conf, verbose=False)[0]
    if res.boxes is None:
        return []
    return [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().numpy()]


def face_region(box, grow: float, include_hair: bool):
    """Detected face box -> (x0, y0, x1, y1) of the grown face area, not clipped to the image."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * grow, (y1 - y0) * grow
    if include_hair:
        # extend upward by ~60% of face height and widen a little
        cy -= bh * 0.25
        bh *= 1.5
        bw *= 1.15
    return cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2


def make_mask(size, boxes, grow: float, feather: int, include_hair: bool,
              invert: bool = False) -> Image.Image:
    """White (trained) everywhere and black over faces; with invert, the opposite."""
    face, rest = (255, 0) if invert else (0, 255)
    w, h = size
    mask = Image.new("L", (w, h), rest)
    if not boxes:
        return mask
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        draw.ellipse(list(face_region(box, grow, include_hair)), fill=face)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    return mask


# --- per-image API ---------------------------------------------------------------
# What the pipeline tool calls, one image at a time: plan() detects the faces
# of the upright RGB pixels and keeps the mask options, apply() draws the mask.
# The command line goes through the same two functions.

_model = None


def model_lazy(name: str = DEFAULT_MODEL):
    """The face detector, loaded on first use and kept."""
    global _model
    if _model is None:
        _model = load_model(name)
    return _model


def unload() -> None:
    """Drop the detector loaded by model_lazy(), so its memory can go."""
    global _model
    _model = None


def plan(array: np.ndarray, head: dict | None = None, options: dict | None = None) -> dict:
    """The faces of one image. array: the upright RGB uint8 pixels (head is
    not needed; it is accepted for the uniform call); options: conf (detector
    threshold, default 0.3), grow (default 1.35), feather (default 12),
    include_hair and invert (default False), model (default model_lazy()).
    -> {"boxes": [[x0, y0, x1, y1], ...], "size": [w, h], and the mask options}"""
    opts = {"conf": 0.3, "grow": 1.35, "feather": 12, "include_hair": False, "invert": False, **(options or {})}
    model = opts.pop("model", None) or model_lazy()
    img = Image.fromarray(np.ascontiguousarray(array))
    boxes = [list(b) for b in face_boxes(model, img, opts["conf"])]
    return {"boxes": boxes, "size": [img.width, img.height], **opts}


def apply(array: np.ndarray, plan: dict) -> np.ndarray:
    """The mask of array as a uint8 HxW array: 255 where the training loss
    counts, 0 over the faces (the other way round with invert). The mask is
    drawn at the size of array: when the faces were found on a larger image
    they are scaled to it."""
    h, w = array.shape[:2]
    pw, ph = plan.get("size") or [w, h]
    boxes = plan["boxes"]
    if (pw, ph) != (w, h) and boxes:
        sx, sy = w / pw, h / ph
        boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]
    mask = make_mask((w, h), boxes, plan.get("grow", 1.35), plan.get("feather", 12),
                     plan.get("include_hair", False), plan.get("invert", False))
    return np.asarray(mask)


def move_old_masks(old: str, new: str) -> None:
    """The masks of an earlier run without mask_dir, from masks into _controls:
    one rename, or file by file when _controls exists (a file there is never
    replaced; the old one stays)."""
    if not os.path.isdir(old):
        return
    if any(os.path.splitext(f)[1].lower() not in MASK_EXTS or not os.path.isfile(os.path.join(old, f))
           for f in os.listdir(old)):
        print(f"{old} holds files other than masks; left as it is")
        return
    if not os.path.lexists(new):
        os.rename(old, new)
        print(f"renamed {old} to {new}")
        return
    left = 0
    for f in os.listdir(old):
        if os.path.lexists(os.path.join(new, f)):
            left += 1
        else:
            os.replace(os.path.join(old, f), os.path.join(new, f))
    if left:
        print(f"{left} files of {old} stay there, {new} has files of the same names")
    else:
        os.rmdir(old)
        print(f"moved the masks of {old} into {new}")


def is_old_masks_dir(d: str) -> bool:
    """A masks folder of an earlier run: it holds a mask file named like an
    image in the folder above. A folder of images that is only named masks is
    not one."""
    up = os.path.dirname(d)
    try:
        stems = {os.path.splitext(f)[0].lower() for f in os.listdir(up)
                 if os.path.splitext(f)[1].lower() in IMG_EXTS and os.path.isfile(os.path.join(up, f))}
        return any(os.path.splitext(f)[1].lower() in MASK_EXTS and os.path.splitext(f)[0].lower() in stems
                   for f in os.listdir(d))
    except OSError:
        return False


def image_folders(img_dir: str, skip=(), move_old: bool = False, prune=None):
    """Yield (folder, image file names) for img_dir and every folder under it
    that holds images; folder is the path from img_dir, "" for img_dir itself.

    Not entered: folders whose name starts with a dot (AI Toolkit does not
    train them), _controls folders, the masks folders of an earlier run (with
    move_old they are renamed to _controls first), the folders in skip (the
    mask and preview folders of this run, when they lie inside img_dir) and
    the folders that prune(path) is true for."""
    skip = {os.path.normcase(os.path.abspath(p)) for p in skip if p}
    for dirpath, dirnames, filenames in os.walk(img_dir):
        keep = []
        for d in sorted(dirnames, key=str.lower):
            path = os.path.join(dirpath, d)
            if d.startswith(".") or d.lower() == MASKS_DIRNAME or os.path.normcase(os.path.abspath(path)) in skip:
                continue
            if d.lower() == OLD_MASKS_DIRNAME and is_old_masks_dir(path):
                if move_old:
                    move_old_masks(path, os.path.join(dirpath, MASKS_DIRNAME))
                continue
            if prune is not None and prune(path):
                continue
            keep.append(d)
        dirnames[:] = keep
        files = sorted(f for f in filenames if os.path.splitext(f)[1].lower() in IMG_EXTS)
        if files:
            rel = os.path.relpath(dirpath, img_dir)
            yield ("" if rel == os.curdir else rel), files


def existing_masks(mask_dir: str) -> dict:
    """stem (lower case) -> the mask files of that stem in mask_dir, the one
    AI Toolkit reads first."""
    out = {}
    try:
        names = [f for f in os.listdir(mask_dir) if os.path.splitext(f)[1].lower() in MASK_EXTS]
    except OSError:
        return out
    for f in sorted(names, key=lambda f: (MASK_EXTS.index(os.path.splitext(f)[1].lower()), f.lower())):
        out.setdefault(os.path.splitext(f)[0].lower(), []).append(f)
    return out


def save_mask(mask, path: str) -> None:
    """In the format the extension names: JPEG without chroma subsampling, WebP lossless, else PNG."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        mask.save(path, "JPEG", quality=MASK_JPEG_QUALITY, subsampling=0)
    elif ext == ".webp":
        mask.save(path, "WEBP", lossless=True)
    else:
        mask.save(path, "PNG")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("img_dir")
    ap.add_argument("mask_dir", nargs="?", default=None,
                    help="output dir for masks; the subfolders of img_dir are made again inside it "
                         "(default: a _controls folder inside each image folder)")
    ap.add_argument("--grow", type=float, default=1.35, help="scale factor on the detected face box")
    ap.add_argument("--feather", type=int, default=12, help="Gaussian blur radius in px for the mask edge")
    ap.add_argument("--conf", type=float, default=0.3, help="detector confidence threshold")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="adetailer face model file name")
    ap.add_argument("--include-hair", action="store_true", help="extend the ellipse upward to cover hair")
    ap.add_argument("--invert", action="store_true",
                    help="train only the faces: white ellipses on black, surroundings masked")
    ap.add_argument("--preview", default=None, help="optional dir for overlay previews")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.img_dir):
        sys.exit(f"not a directory: {args.img_dir}")
    # The subfolders of img_dir are read too. With mask_dir the masks of
    # <img_dir>/<sub> go to <mask_dir>/<sub>; without it every image folder gets
    # its own _controls, as the other dataset tools expect.
    default_dir = args.mask_dir is None
    if default_dir:
        move_old_masks(os.path.join(args.img_dir, OLD_MASKS_DIRNAME), os.path.join(args.img_dir, MASKS_DIRNAME))
        print(f"mask_dir not given, the masks of each image folder go into its {MASKS_DIRNAME} subfolder")

    folders = list(image_folders(args.img_dir, skip=(args.mask_dir, args.preview), move_old=default_dir))
    total = sum(len(files) for _, files in folders)
    if not total:
        sys.exit(f"no images in {args.img_dir} or its subfolders")

    model = load_model(args.model)
    options = {"conf": args.conf, "grow": args.grow, "feather": args.feather, "include_hair": args.include_hair,
               "invert": args.invert, "model": model}
    no_face, shadowed = [], []
    i = 0
    for rel, files in folders:
        src_dir = os.path.join(args.img_dir, rel)
        out_dir = os.path.join(src_dir, MASKS_DIRNAME) if default_dir else os.path.join(args.mask_dir, rel)
        existing = existing_masks(out_dir)
        made = False
        for f in files:
            i += 1
            stem = os.path.splitext(f)[0]
            found = existing.get(stem.lower(), [])
            if found and not args.overwrite:
                continue
            if not made:
                os.makedirs(out_dir, exist_ok=True)
                if args.preview:
                    os.makedirs(os.path.join(args.preview, rel), exist_ok=True)
                made = True
            out = os.path.join(out_dir, found[0] if found else stem + ".png")
            shadowed += [os.path.join(out_dir, m) for m in found[1:]]
            img = ImageOps.exif_transpose(Image.open(os.path.join(src_dir, f))).convert("RGB")
            array = np.asarray(img)
            p = plan(array, None, options)
            boxes = p["boxes"]
            if not boxes:
                no_face.append(os.path.join(rel, f))
            mask = Image.fromarray(apply(array, p))
            save_mask(mask, out)
            if args.preview:
                red = Image.new("RGB", img.size, (255, 0, 0))
                alpha = ImageOps.invert(mask).point(lambda v: int(v * 0.55))
                prev = img.copy()
                prev.paste(red, (0, 0), alpha)
                prev.save(os.path.join(args.preview, rel, stem + ".jpg"), quality=85)
            print(f"[{i}/{total}] {os.path.join(rel, f)}: {len(boxes)} face(s)", flush=True)

    if shadowed:
        print()
        print(f"{len(shadowed)} older mask(s) with the name of a newer one and another extension; "
              f"AI Toolkit never reads them (it takes {', '.join(MASK_EXTS)} in this order), delete them:")
        for f in shadowed:
            print("  ", f)

    if no_face:
        colour = "black: nothing in it is trained" if args.invert else "white"
        print(f"\n{len(no_face)} image(s) with no detected face (mask is all {colour}):")
        for f in no_face:
            print("  ", f)


if __name__ == "__main__":
    main()
