"""
Step 2 of the ML pipeline: train one model (experiment E1).

  python train.py --crop chili --model mobilenet --seed 1
  python train.py --crop chili --model scratch   --seed 1

Both models get exactly the same:
  - data splits, 224x224 input, augmentation layers
  - classification head (global average pooling -> dropout -> softmax)
  - optimiser (Adam), batch size (32), weighted cross-entropy loss
  - training budget: at most 30 epochs, early stopping with patience 5
    (not before epoch 5)
so the ONLY difference is the feature extractor and its initialisation.

MobileNetV2 is trained in two phases inside the same 30-epoch budget:
  phase 1 (max 15 epochs): pretrained base frozen, only the head learns, lr = 1e-3
  phase 2 (max 15 epochs): top 30 base layers unfrozen, lr = 1e-4 (10x lower)

Augmentation and pixel scaling are layers INSIDE the model, so the saved
model expects raw RGB pixels (0-255). The worker therefore does not need
to know which preprocessing each model uses.

Output (in models/):
  <crop>_<model>_s<seed>.keras      the trained model
  <crop>_<model>_s<seed>.json       class names, training time, epochs, history
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers

HERE = Path(__file__).resolve().parent
IMG = 224
BATCH = 32
MAX_EPOCHS = 30
PATIENCE = 5


def load_split(crop, split, shuffle, seed):
    return keras.utils.image_dataset_from_directory(
        HERE / "data" / "splits" / crop / split,
        image_size=(IMG, IMG),
        batch_size=BATCH,
        label_mode="int",
        shuffle=shuffle,
        seed=seed,
    )


def class_weights(train_dir: Path, class_names):
    """Weight each class inversely to its frequency (rare classes count more)."""
    counts = np.array([len(list((train_dir / c).glob("*.jpg"))) for c in class_names])
    weights = counts.sum() / (len(class_names) * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def augmentation(seed):
    # Simulates field conditions: different angles, framing, light and contrast.
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(0.15, seed=seed),
            layers.RandomZoom(0.15, seed=seed),
            layers.RandomBrightness(0.25, value_range=(0, 255), seed=seed),
            layers.RandomContrast(0.25, seed=seed),
        ],
        name="augmentation",
    )


def head(x, n_classes):
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return layers.Dense(n_classes, activation="softmax", name="predictions")(x)


def build_scratch(n_classes, seed):
    inputs = keras.Input((IMG, IMG, 3))
    x = augmentation(seed)(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    return keras.Model(inputs, head(x, n_classes), name="scratch_cnn"), None


def build_mobilenet(n_classes, seed):
    base = keras.applications.MobileNetV2(
        input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = keras.Input((IMG, IMG, 3))
    x = augmentation(seed)(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)  # MobileNetV2 expects [-1, 1]
    x = base(x, training=False)  # keep BatchNorm in inference mode while fine-tuning
    return keras.Model(inputs, head(x, n_classes), name="mobilenetv2"), base


def fit(model, train, val, lr, epochs, cw, initial_epoch=0):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    # start_from_epoch: never stop during the first 5 epochs. A CNN trained from
    # scratch needs a few epochs before validation loss starts to fall, and
    # stopping it too early would make the comparison with MobileNetV2 unfair.
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True,
        start_from_epoch=5,
    )
    return model.fit(
        train,
        validation_data=val,
        epochs=initial_epoch + epochs,
        initial_epoch=initial_epoch,
        class_weight=cw,
        callbacks=[stop],
        verbose=2,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", required=True)
    ap.add_argument("--model", required=True, choices=["scratch", "mobilenet"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS,
                    help="only lower this for a quick test run")
    args = ap.parse_args()

    keras.utils.set_random_seed(args.seed)
    train = load_split(args.crop, "train", True, args.seed)
    val = load_split(args.crop, "val", False, args.seed)
    class_names = train.class_names
    cw = class_weights(HERE / "data" / "splits" / args.crop / "train", class_names)
    train = train.prefetch(tf.data.AUTOTUNE)
    val = val.prefetch(tf.data.AUTOTUNE)
    n = len(class_names)
    print(f"Classes ({n}): {class_names}\nClass weights: {cw}")

    t0 = time.time()
    history = {}
    if args.model == "scratch":
        model, _ = build_scratch(n, args.seed)
        h = fit(model, train, val, 1e-3, args.max_epochs, cw)
        history = h.history
        epochs_run = len(h.history["loss"])
    else:
        model, base = build_mobilenet(n, args.seed)
        phase = args.max_epochs // 2
        h1 = fit(model, train, val, 1e-3, phase, cw)
        e1 = len(h1.history["loss"])
        # Phase 2: unfreeze the top 30 layers of the base, 10x lower learning rate.
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        # Keep BatchNorm frozen while fine-tuning: otherwise its running statistics
        # go stale and the model behaves differently in training and test mode.
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        h2 = fit(model, train, val, 1e-4, args.max_epochs - phase, cw, initial_epoch=e1)
        history = {k: h1.history[k] + h2.history[k] for k in h1.history}
        epochs_run = e1 + len(h2.history["loss"])
    train_time = time.time() - t0

    out = HERE / "models"
    out.mkdir(exist_ok=True)
    name = f"{args.crop}_{args.model}_s{args.seed}"
    model.save(out / f"{name}.keras")
    meta = {
        "crop": args.crop,
        "model": args.model,
        "seed": args.seed,
        "class_names": class_names,
        "train_time_s": round(train_time, 1),
        "epochs_run": epochs_run,
        "params": int(model.count_params()),
        "model_size_mb": round((out / f"{name}.keras").stat().st_size / 1e6, 2),
        "gpu": bool(tf.config.list_physical_devices("GPU")),
        "history": {k: [float(v) for v in vals] for k, vals in history.items()},
    }
    (out / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {out / name}.keras  ({train_time / 60:.1f} min, {epochs_run} epochs)")


if __name__ == "__main__":
    main()
