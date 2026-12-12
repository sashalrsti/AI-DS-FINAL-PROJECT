"""
Makes PLACEHOLDER models so the distributed system can be built and tested
before the real models are trained.

Run it inside the worker image (TensorFlow is already installed there):

  docker run --rm -v "$PWD/scripts:/s" -v "$PWD/worker/models:/out" \
      local/crop-worker:1 python /s/make_placeholder_models.py /out

Each placeholder is a MobileNetV2 with RANDOM weights and the same input
pipeline as the real models (raw 0-255 pixels in, scaling inside the model).
Its predictions are meaningless, but it costs exactly as much CPU per image as
the real MobileNetV2. So the distributed-system experiments (E3-E6: latency,
throughput, scaling, fault tolerance, replication) give valid numbers even
with placeholders. Replace them with the real models later
(ml/export_for_worker.py) and rebuild the worker image.

tau = 0.0 means "never reject", because random confidences would otherwise
reject almost everything.
"""
import json
import sys
from pathlib import Path

import keras
from keras import layers

CLASSES = {
    "rice": ["bacterial_leaf_blight", "brown_spot", "healthy", "leaf_blast", "leaf_scald",
             "narrow_brown_spot", "rice_hispa", "sheath_blight"],
    "chili": ["bacterial_spot", "cercospora_leaf_spot", "healthy", "leaf_curl",
              "nutrient_deficiency", "powdery_mildew"],
    "tomato": ["bacterial_spot", "early_blight", "healthy", "late_blight", "leaf_mold",
               "mosaic_virus", "septoria_leaf_spot", "spider_mites", "target_spot",
               "yellow_leaf_curl"],
}

out = Path(sys.argv[1] if len(sys.argv) > 1 else "worker/models")
out.mkdir(parents=True, exist_ok=True)
for crop, classes in CLASSES.items():
    base = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
    inputs = keras.Input((224, 224, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(len(classes), activation="softmax")(x)
    keras.Model(inputs, outputs).save(out / f"{crop}.keras")
    (out / f"{crop}.json").write_text(json.dumps({
        "class_names": classes, "tau": 0.0, "healthy_class": "healthy",
        "source": "PLACEHOLDER (random weights, MobileNetV2 architecture)"}, indent=2))
    print(f"{crop}: placeholder saved ({len(classes)} classes)")
print(f"Done. Models in {out}. Now run ./scripts/build_and_push.sh")
