"""
Step 3 of the ML pipeline: evaluate trained models (experiment E2).

  python evaluate.py --name chili_mobilenet_s1     # one model
  python evaluate.py --all                         # every model in models/

For each model this:
  1. Chooses the rejection threshold tau on the VALIDATION set only:
     tau = 10th percentile of the top-class confidence, so about 10% of
     validation images would be rejected. (Rule fixed in advance.)
  2. Evaluates on the in-distribution TEST split: accuracy, macro-F1 with a
     95% bootstrap CI, per-class report, confusion matrix, rejection rate,
     accuracy on accepted images.
  3. Measures CPU inference time per image (batch size 1, like the worker).
  4. Evaluates on every CROSS-SOURCE field set, using only the classes it
     shares with the training data. The generalisation gap is
         macro-F1(test split, shared classes only) - macro-F1(cross set)
     so both sides are computed on the SAME classes. A 95% bootstrap CI of
     the gap is computed by resampling both sets.
  5. Evaluates on every BINARY set (e.g. Indonesian West Java chili):
     any disease prediction counts as "diseased".

Output:
  results/eval/<name>.json         all metrics
  results/preds/<name>_test.npz    test predictions (used by stats.py for McNemar)
  results/figures/<name>_cm.png    confusion matrix of the test split
"""
import argparse
import json
import time

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import (HERE, bootstrap_ci, list_folder, load_images,
                    load_model_and_meta, macro_f1, predict)

REJECT_QUANTILE = 10  # percent of validation images rejected


def save_confusion(cm, class_names, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.0 + 0.6 * len(class_names),) * 2)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cpu_latency_ms(model, paths, n=50):
    import tensorflow as tf
    sample = load_images(paths[:n])
    with tf.device("/CPU:0"):
        model(sample[:1], training=False)  # warm-up
        t0 = time.perf_counter()
        for i in range(len(sample)):
            model(sample[i:i + 1], training=False)
    return 1000 * (time.perf_counter() - t0) / len(sample)


def evaluate(name, cfg):
    model, meta = load_model_and_meta(name)
    crop = meta["crop"]
    classes = meta["class_names"]
    c2i = {c: i for i, c in enumerate(classes)}
    all_labels = list(range(len(classes)))
    split_dir = HERE / "data" / "splits" / crop
    res = {"name": name, "crop": crop, "model": meta["model"], "seed": meta["seed"],
           "train_time_s": meta["train_time_s"], "epochs_run": meta["epochs_run"],
           "model_size_mb": meta["model_size_mb"], "params": meta["params"]}

    # 1. Rejection threshold from the validation set
    vp, _ = list_folder(split_dir / "val", c2i)
    val_conf = predict(model, vp).max(axis=1)
    tau = float(np.percentile(val_conf, REJECT_QUANTILE))
    res["tau"] = tau

    # 2. In-distribution test split
    tp, ty = list_folder(split_dir / "test", c2i)
    probs = predict(model, tp)
    pred = probs.argmax(1)
    conf = probs.max(1)
    accepted = conf >= tau
    res["test"] = {
        "n": len(ty),
        "accuracy": float(accuracy_score(ty, pred)),
        "macro_f1": macro_f1(ty, pred, all_labels),
        "macro_f1_ci95": bootstrap_ci(lambda i: macro_f1(ty[i], pred[i], all_labels), len(ty)),
        "rejection_rate": float(1 - accepted.mean()),
        "accuracy_on_accepted": float(accuracy_score(ty[accepted], pred[accepted])) if accepted.any() else None,
        "per_class": classification_report(ty, pred, labels=all_labels, target_names=classes,
                                           output_dict=True, zero_division=0),
    }
    cm = confusion_matrix(ty, pred, labels=all_labels)
    res["test"]["confusion_matrix"] = cm.tolist()
    save_confusion(cm, classes, f"{name} - test", HERE / "results" / "figures" / f"{name}_cm.png")
    (HERE / "results" / "preds").mkdir(parents=True, exist_ok=True)
    np.savez(HERE / "results" / "preds" / f"{name}_test.npz",
             y_true=ty, y_pred=pred, conf=conf, paths=np.array([str(p.name) for p in tp]))

    # 3. CPU inference time
    res["cpu_ms_per_image"] = round(cpu_latency_ms(model, tp), 2)

    # 4. Cross-source field sets (shared classes only)
    res["cross"] = {}
    for set_name in cfg["crops"][crop].get("cross", {}):
        cdir = HERE / "data" / "cross" / crop / set_name
        if not cdir.exists():
            continue
        shared = sorted({p.name for p in cdir.iterdir() if p.is_dir()} & set(classes))
        sh = [c2i[c] for c in shared]
        cp, cy = list_folder(cdir, {c: c2i[c] for c in shared})
        cpred = predict(model, cp).argmax(1)
        in_mask = np.isin(ty, sh)               # test images of the shared classes
        ty_s, pred_s = ty[in_mask], pred[in_mask]
        f1_in = macro_f1(ty_s, pred_s, sh)
        f1_cross = macro_f1(cy, cpred, sh)
        rng = np.random.default_rng(0)
        gaps = [macro_f1(ty_s[a], pred_s[a], sh) - macro_f1(cy[b], cpred[b], sh)
                for a, b in ((rng.integers(0, len(ty_s), len(ty_s)),
                              rng.integers(0, len(cy), len(cy))) for _ in range(1000))]
        res["cross"][set_name] = {
            "shared_classes": shared,
            "n": len(cy),
            "accuracy": float(accuracy_score(cy, cpred)),
            "macro_f1": f1_cross,
            "macro_f1_ci95": bootstrap_ci(lambda i: macro_f1(cy[i], cpred[i], sh), len(cy)),
            "macro_f1_test_same_classes": f1_in,
            "gap": f1_in - f1_cross,
            "gap_ci95": (float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))),
            "confusion_matrix": confusion_matrix(cy, cpred, labels=all_labels).tolist(),
        }

    # 5. Binary healthy-vs-diseased sets
    res["binary"] = {}
    healthy = cfg.get("healthy_class", "healthy")
    for set_name in cfg["crops"][crop].get("binary", {}):
        bdir = HERE / "data" / "binary" / crop / set_name
        if not bdir.exists() or healthy not in c2i:
            continue
        bp, by = list_folder(bdir, {"healthy": 0, "diseased": 1})
        bpred = (predict(model, bp).argmax(1) != c2i[healthy]).astype(int)
        tp_ = int(((bpred == 1) & (by == 1)).sum())
        tn_ = int(((bpred == 0) & (by == 0)).sum())
        res["binary"][set_name] = {
            "n": len(by),
            "accuracy": float(accuracy_score(by, bpred)),
            "macro_f1": macro_f1(by, bpred, [0, 1]),
            "macro_f1_ci95": bootstrap_ci(lambda i: macro_f1(by[i], bpred[i], [0, 1]), len(by)),
            "sensitivity": tp_ / max(int((by == 1).sum()), 1),   # diseased correctly flagged
            "specificity": tn_ / max(int((by == 0).sum()), 1),   # healthy correctly passed
        }

    out = HERE / "results" / "eval" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    t = res["test"]
    print(f"{name}: test macro-F1 {t['macro_f1']:.3f}, acc {t['accuracy']:.3f}, "
          f"tau {tau:.2f}, CPU {res['cpu_ms_per_image']} ms/img")
    for s, r in res["cross"].items():
        print(f"   cross {s}: macro-F1 {r['macro_f1']:.3f}  gap {r['gap']:+.3f} "
              f"CI [{r['gap_ci95'][0]:+.3f}, {r['gap_ci95'][1]:+.3f}]")
    for s, r in res["binary"].items():
        print(f"   binary {s}: macro-F1 {r['macro_f1']:.3f}  sens {r['sensitivity']:.2f} "
              f"spec {r['specificity']:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--name", help="e.g. chili_mobilenet_s1")
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    names = ([args.name] if args.name else
             sorted(p.stem for p in (HERE / "models").glob("*.keras")))
    for n in names:
        evaluate(n, cfg)
