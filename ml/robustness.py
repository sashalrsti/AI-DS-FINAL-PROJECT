"""
Step 4 of the ML pipeline: controlled robustness test (experiment E2b).

  python robustness.py --all
  python robustness.py --name chili_mobilenet_s1

Takes the clean in-distribution TEST images and degrades them in a
controlled way, one corruption type at a time, at severity 1 (mild) to
5 (severe). Severity 0 is the clean image. This shows WHICH real-world
condition hurts the model most, without needing field work.

  blur          shaky or out-of-focus phone photo      (Gaussian blur radius)
  low_light     shade, early morning                   (brightness factor < 1)
  overexposure  harsh midday sun                       (brightness factor > 1)
  jpeg          compressed / forwarded photo (WhatsApp) (JPEG quality)
  noise         cheap camera sensor in low light       (Gaussian noise std)

Output: results/robustness.csv
        results/figures/robustness_<crop>.png
"""
import argparse
import csv
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score

from common import HERE, list_folder, load_model_and_meta, macro_f1, predict

SEVERITY = {
    "blur":         [1, 2, 3, 4, 6],              # blur radius in pixels
    "low_light":    [0.8, 0.6, 0.45, 0.3, 0.2],   # brightness factor
    "overexposure": [1.3, 1.6, 1.9, 2.2, 2.6],    # brightness factor
    "jpeg":         [40, 25, 15, 10, 5],          # JPEG quality
    "noise":        [8, 16, 24, 32, 48],          # noise std on 0-255 scale
}


def make_transform(kind, level, seed=0):
    if kind == "blur":
        return lambda im: im.filter(ImageFilter.GaussianBlur(level))
    if kind in ("low_light", "overexposure"):
        return lambda im: ImageEnhance.Brightness(im).enhance(level)
    if kind == "jpeg":
        def jpeg(im):
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=level)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return jpeg
    if kind == "noise":
        rng = np.random.default_rng(seed)  # same noise pattern for every model
        def noise(im):
            a = np.asarray(im, dtype=np.float32) + rng.normal(0, level, (im.size[1], im.size[0], 3))
            return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        return noise
    raise ValueError(kind)


def run(name, writer):
    model, meta = load_model_and_meta(name)
    crop, classes = meta["crop"], meta["class_names"]
    c2i = {c: i for i, c in enumerate(classes)}
    labels = list(range(len(classes)))
    paths, y = list_folder(HERE / "data" / "splits" / crop / "test", c2i)

    clean = predict(model, paths).argmax(1)
    base = [name, crop, meta["model"], meta["seed"]]
    writer.writerow(base + ["clean", 0, "", macro_f1(y, clean, labels), accuracy_score(y, clean)])
    for kind, levels in SEVERITY.items():
        for sev, level in enumerate(levels, start=1):
            pred = predict(model, paths, transform=make_transform(kind, level)).argmax(1)
            f1 = macro_f1(y, pred, labels)
            writer.writerow(base + [kind, sev, level, f1, accuracy_score(y, pred)])
            print(f"{name:28s} {kind:13s} severity {sev}: macro-F1 {f1:.3f}")


def plot(csv_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(csv_path)
    clean = df[df.corruption == "clean"]
    for crop, dcrop in df.groupby("crop"):
        kinds = list(SEVERITY)
        fig, axes = plt.subplots(1, len(kinds), figsize=(3.2 * len(kinds), 3.2), sharey=True)
        for ax, kind in zip(axes, kinds):
            for model, dm in dcrop.groupby("model"):
                rows = pd.concat([clean[(clean.crop == crop) & (clean.model == model)],
                                  dm[dm.corruption == kind]])
                g = rows.groupby("severity").macro_f1
                ax.errorbar(g.mean().index, g.mean(), yerr=g.std().fillna(0),
                            marker="o", capsize=3, label=model)
            ax.set_title(kind)
            ax.set_xlabel("severity")
            ax.set_xticks(range(6))
        axes[0].set_ylabel("macro-F1 (mean ± SD over seeds)")
        axes[0].legend()
        fig.suptitle(f"Robustness to image corruption - {crop}")
        fig.tight_layout()
        out = HERE / "results" / "figures" / f"robustness_{crop}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--name")
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()
    names = ([args.name] if args.name else
             sorted(p.stem for p in (HERE / "models").glob("*.keras")))
    out = HERE / "results" / "robustness.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["name", "crop", "model", "seed", "corruption", "severity",
              "level", "macro_f1", "accuracy"]
    # Keep earlier rows of OTHER models, so re-running a model never duplicates rows.
    old = []
    if out.exists():
        with open(out) as f:
            old = [r for r in csv.reader(f)][1:]
        old = [r for r in old if r and r[0] not in names]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(old)
        for n in names:
            run(n, w)
    plot(out)
