"""
Step 1 of the ML pipeline: prepare the datasets.

Two commands:

  python prepare_data.py inspect --root raw/chili_train
      Lists every folder that contains images (relative to --root) with its
      image count. Copy these folder paths into config.yaml.

  python prepare_data.py prepare
      For every crop in config.yaml:
        1. Reads only the folders listed in the config (so pre-augmented
           folders are skipped).
        2. Converts to RGB, resizes to 224x224 and re-saves as JPEG
           (this also strips EXIF/GPS metadata).
        3. Finds duplicates and near-duplicates with a perceptual hash.
           Images with the same hash form a "group" and always go to the
           SAME split, so the model is never tested on a copy of a
           training image (data leakage).
        4. Splits the training dataset about 70/15/15 (train/val/test),
           stratified by class and grouped by hash.
        5. Copies the cross-source and binary test sets, and drops any test
           image whose hash also appears in the training data.

Output:
  data/splits/<crop>/{train,val,test}/<class>/*.jpg
  data/cross/<crop>/<set name>/<class>/*.jpg
  data/binary/<crop>/<set name>/{healthy,diseased}/*.jpg
  data/summary.csv     (image counts per crop / split / class)
"""
import argparse
import csv
import shutil
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import imagehash
import numpy as np
import yaml
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
HERE = Path(__file__).resolve().parent


def list_images(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


# ---------------------------------------------------------------- inspect
def inspect(root: Path):
    if not root.exists():
        raise SystemExit(f"Folder not found: {root}")
    counts = Counter()
    for p in list_images(root):
        counts[str(p.parent.relative_to(root))] += 1
    print(f"Folders with images under {root}:\n")
    for folder, n in sorted(counts.items()):
        print(f'  "{folder}": {n} images')
    print(f"\nTotal: {sum(counts.values())} images in {len(counts)} folders")


# ---------------------------------------------------------------- prepare
def _process(args):
    """Load one image, resize, save to a temp path, return its hash."""
    src, dst, size = args
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = im.resize((size, size), Image.BILINEAR)
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=95)  # re-encoding drops EXIF/GPS
            return str(dst), str(imagehash.phash(im))
    except Exception as e:  # corrupted file
        print(f"  ! skipped unreadable image {src}: {e}")
        return None


def collect(source_cfg, stage_dir: Path, size: int, pool, cap=None, seed=42):
    """Resize every mapped image into stage_dir. Returns list of (path, class, hash).
    cap: keep at most this many images per class (random, fixed seed)."""
    root = HERE / source_cfg["root"]
    if not root.exists():
        raise SystemExit(f"Dataset folder not found: {root}")
    jobs, labels = [], []
    for folder, cls in source_cfg["classes"].items():
        folder_path = root / folder
        if not folder_path.exists():
            raise SystemExit(
                f'Folder "{folder}" not found under {root}. '
                f"Run: python prepare_data.py inspect --root {source_cfg['root']}"
            )
        for i, src in enumerate(list_images(folder_path)):
            # file name includes the whole folder path, so "train/Tomato leaf" and
            # "test/Tomato leaf" can both map to the same class without overwriting
            tag = "".join(ch if ch.isalnum() else "_" for ch in folder)
            dst = stage_dir / cls / f"{tag}_{i:06d}.jpg"
            jobs.append((src, dst, size))
            labels.append(cls)
    if cap:
        rng = np.random.default_rng(seed)
        keep = []
        for cls in dict.fromkeys(labels):
            idx = [i for i, c in enumerate(labels) if c == cls]
            if len(idx) > cap:
                idx = sorted(rng.choice(idx, cap, replace=False))
            keep += idx
        keep.sort()
        jobs = [jobs[i] for i in keep]
        labels = [labels[i] for i in keep]
    results = pool.map(_process, jobs, chunksize=32)
    return [(r[0], cls, r[1]) for r, cls in zip(results, labels) if r is not None]


def copy_items(items, out_dir: Path):
    for path, cls, _ in items:
        dst = out_dir / cls / Path(path).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


def prepare(cfg):
    size, seed = cfg["image_size"], cfg["split_seed"]
    data = HERE / "data"
    stage = data / "_stage"
    for sub in ("splits", "cross", "binary", "_stage"):
        shutil.rmtree(data / sub, ignore_errors=True)
    summary = []

    with Pool() as pool:
        for crop, ccfg in cfg["crops"].items():
            print(f"\n=== {crop} ===")
            items = collect(ccfg["train"], stage / crop / "train", size, pool,
                            cap=cfg.get("max_per_class"), seed=seed)
            paths = np.array([i[0] for i in items])
            y = np.array([i[1] for i in items])
            hashes = [i[2] for i in items]

            # Group identical perceptual hashes -> duplicates stay together.
            group_of = {h: g for g, h in enumerate(dict.fromkeys(hashes))}
            groups = np.array([group_of[h] for h in hashes])
            n_dupes = len(items) - len(group_of)
            print(f"  {len(items)} training-source images, {n_dupes} duplicates grouped")

            # 7 stratified, grouped folds: fold 0 -> test, fold 1 -> val, rest -> train
            # (about 71/14/14 percent).
            sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
            folds = [test_idx for _, test_idx in sgkf.split(paths, y, groups)]
            split_idx = {
                "test": folds[0],
                "val": folds[1],
                "train": np.concatenate(folds[2:]),
            }
            for split, idx in split_idx.items():
                copy_items([items[i] for i in idx], data / "splits" / crop / split)
                for cls, n in Counter(y[idx]).items():
                    summary.append([crop, split, cls, n])
                print(f"  {split}: {len(idx)} images")

            train_hashes = set(hashes)
            for kind in ("cross", "binary"):
                for name, scfg in ccfg.get(kind, {}).items():
                    test_items = collect(scfg, stage / crop / kind / name, size, pool)
                    clean = [t for t in test_items if t[2] not in train_hashes]
                    dropped = len(test_items) - len(clean)
                    copy_items(clean, data / kind / crop / name)
                    for cls, n in Counter(t[1] for t in clean).items():
                        summary.append([crop, f"{kind}:{name}", cls, n])
                    print(f"  {kind} set '{name}': {len(clean)} images "
                          f"({dropped} dropped as duplicates of training images)")

    shutil.rmtree(stage, ignore_errors=True)
    with open(data / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop", "split", "class", "images"])
        w.writerows(sorted(summary))
    print(f"\nDone. Counts written to {data / 'summary.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect")
    p_ins.add_argument("--root", required=True)
    sub.add_parser("prepare")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    args = ap.parse_args()

    if args.cmd == "inspect":
        inspect(HERE / args.root)
    else:
        with open(args.config) as f:
            prepare(yaml.safe_load(f))
