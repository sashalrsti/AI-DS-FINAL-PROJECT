"""
Converts a dataset exported from Roboflow / LabelImg in YOLO format
(folders like train/images + train/labels and a data.yaml with class names)
into one folder per class, which prepare_data.py expects.

  python tools/yolo_to_folders.py raw/westjava_download raw/chili_binary_westjava

Rules:
  - an image whose boxes all have the SAME class goes to <out>/<class name>/
  - an image with boxes of DIFFERENT classes is skipped (label unclear)
  - an image with no label file or no boxes is skipped
Afterwards run:  python prepare_data.py inspect --root raw/chili_binary_westjava
"""
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

src, out = Path(sys.argv[1]), Path(sys.argv[2])
yamls = list(src.rglob("data.yaml"))
if not yamls:
    raise SystemExit("data.yaml not found - is this a YOLO export?")
names = yaml.safe_load(yamls[0].read_text())["names"]
if isinstance(names, dict):
    names = [names[k] for k in sorted(names)]
print("classes in data.yaml:", names)

stats = Counter()
for img in src.rglob("*"):
    if img.suffix.lower() not in {".jpg", ".jpeg", ".png"} or img.parent.name != "images":
        continue
    lab = img.parent.parent / "labels" / (img.stem + ".txt")
    ids = {int(line.split()[0]) for line in lab.read_text().splitlines() if line.strip()} if lab.exists() else set()
    if len(ids) != 1:
        stats["skipped (no label)" if not ids else "skipped (mixed classes)"] += 1
        continue
    cls = names[ids.pop()]
    dst = out / cls / f"{img.parent.parent.name}_{img.name}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dst)
    stats[cls] += 1
for k, v in sorted(stats.items()):
    print(f"  {k}: {v}")
