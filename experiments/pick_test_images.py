"""
Copies a fixed pool of test images (default 70 per crop, about 200 in total)
from ml/data/splits/<crop>/test into experiments/test_images/<crop>/.
The same pool is used in every load experiment, so runs are comparable.

  python pick_test_images.py
"""
import random
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "ml" / "data" / "splits"
PER_CROP = 70

for crop_dir in sorted(SRC.iterdir()):
    files = sorted((crop_dir / "test").rglob("*.jpg"))
    chosen = random.Random(42).sample(files, min(PER_CROP, len(files)))
    out = HERE / "test_images" / crop_dir.name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for i, f in enumerate(chosen):
        shutil.copy2(f, out / f"{i:03d}.jpg")
    print(f"{crop_dir.name}: {len(chosen)} images")
