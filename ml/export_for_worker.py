"""
Step 6 of the ML pipeline: copy the model to deploy for each crop into the worker.

  python export_for_worker.py                 # picks the best model per crop automatically
  python export_for_worker.py --use chili=chili_mobilenet_s2 rice=rice_mobilenet_s1

Automatic choice: the model type (mobilenet/scratch) with the higher MEAN
test macro-F1 for that crop, and within it the seed with the MEDIAN test
macro-F1, so the deployed model is representative, not the luckiest run.

Writes for every crop:
  ../system/worker/models/<crop>.keras
  ../system/worker/models/<crop>.json   {class_names, tau, healthy_class, source}
"""
import argparse
import json
import shutil
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "system" / "worker" / "models"


def pick(crop, evals):
    mine = [e for e in evals if e["crop"] == crop]
    by_model = {}
    for e in mine:
        by_model.setdefault(e["model"], []).append(e)
    best_type = max(by_model, key=lambda m: sum(e["test"]["macro_f1"] for e in by_model[m]) / len(by_model[m]))
    runs = sorted(by_model[best_type], key=lambda e: e["test"]["macro_f1"])
    return runs[len(runs) // 2]  # median seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", nargs="*", default=[], help="crop=model_name overrides")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    evals = [json.loads(p.read_text()) for p in (HERE / "results" / "eval").glob("*.json")]
    overrides = dict(x.split("=", 1) for x in args.use)
    DEST.mkdir(parents=True, exist_ok=True)

    for crop in cfg["crops"]:
        if crop in overrides:
            e = json.loads((HERE / "results" / "eval" / f"{overrides[crop]}.json").read_text())
        else:
            if not any(x["crop"] == crop for x in evals):
                print(f"skip {crop}: no evaluated models")
                continue
            e = pick(crop, evals)
        name = e["name"]
        meta = json.loads((HERE / "models" / f"{name}.json").read_text())
        shutil.copy2(HERE / "models" / f"{name}.keras", DEST / f"{crop}.keras")
        (DEST / f"{crop}.json").write_text(json.dumps({
            "class_names": meta["class_names"],
            "tau": e["tau"],
            "healthy_class": cfg.get("healthy_class", "healthy"),
            "source": name,
            "test_macro_f1": e["test"]["macro_f1"],
        }, indent=2))
        print(f"{crop}: deployed {name} (test macro-F1 {e['test']['macro_f1']:.3f}, tau {e['tau']:.2f})")


if __name__ == "__main__":
    main()
