"""Helpers shared by evaluate.py, robustness.py and export_for_worker.py."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
IMG = 224


def load_model_and_meta(name):
    import keras  # imported here so scripts that don't need TF start fast
    model = keras.models.load_model(HERE / "models" / f"{name}.keras")
    meta = json.loads((HERE / "models" / f"{name}.json").read_text())
    return model, meta


def list_folder(root: Path, class_to_idx: dict):
    """Return (paths, labels) for <root>/<class>/*.jpg.
    Classes not in class_to_idx are skipped."""
    paths, labels = [], []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        if cdir.name not in class_to_idx:
            continue
        for f in sorted(cdir.glob("*.jpg")):
            paths.append(f)
            labels.append(class_to_idx[cdir.name])
    return paths, np.array(labels, dtype=int)


def load_images(paths, transform=None):
    arr = np.empty((len(paths), IMG, IMG, 3), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.size != (IMG, IMG):
                im = im.resize((IMG, IMG), Image.BILINEAR)
            if transform is not None:
                im = transform(im)
            arr[i] = np.asarray(im, dtype=np.float32)
    return arr


def predict(model, paths, transform=None, batch=64):
    """Return softmax probabilities, shape (n, n_classes)."""
    out = []
    for i in range(0, len(paths), batch):
        x = load_images(paths[i:i + batch], transform)
        out.append(model(x, training=False).numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def macro_f1(y_true, y_pred, labels):
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def bootstrap_ci(metric_fn, n, n_boot=1000, seed=0):
    """95% percentile bootstrap CI of metric_fn(indices) over n samples."""
    rng = np.random.default_rng(seed)
    vals = [metric_fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
