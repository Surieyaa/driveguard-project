"""
convert_to_tflite.py
---------------------
One-time conversion: models/drowsiness_cnn.h5 (Keras, needs full
TensorFlow, ~1.5GB installed) -> models/drowsiness_cnn.tflite (needs only
`ai-edge-litert`, ~20MB installed).

This matters for hosting on a memory-constrained platform like Render's
free tier (512MB RAM) -- full TensorFlow alone won't comfortably fit
alongside Flask + OpenCV + the app itself. The Flask app (predict.py)
never imports TensorFlow; it only ever loads the .tflite file.

Run this once, locally, wherever you have full TensorFlow installed (e.g.
right after training in Colab, or in a one-off local venv):

    pip install tensorflow
    python models/convert_to_tflite.py

Then deploy with requirements-render.txt (which excludes tensorflow) and
just the resulting drowsiness_cnn.tflite + labels.json in models/.
"""

import os
import tensorflow as tf

IN_PATH = os.path.join(os.path.dirname(__file__), "drowsiness_cnn.h5")
OUT_PATH = os.path.join(os.path.dirname(__file__), "drowsiness_cnn.tflite")


def main():
    if not os.path.exists(IN_PATH):
        raise FileNotFoundError(f"Expected trained model at {IN_PATH}")

    model = tf.keras.models.load_model(IN_PATH)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # quantizes weights, shrinks size
    tflite_model = converter.convert()

    with open(OUT_PATH, "wb") as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"Wrote {OUT_PATH} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
