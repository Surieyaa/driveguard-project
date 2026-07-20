"""
predict.py
----------
Single source of truth for loading the trained model and running inference
on a frame / image. Imported by app.py so the Flask routes stay thin.

Uses a TFLite model + the lightweight `ai-edge-litert` interpreter instead
of full TensorFlow. This is the difference between a ~1.5GB dependency
(tensorflow) and a ~20MB one (ai-edge-litert) -- the deciding factor for
fitting inside Render's free-tier 512MB RAM limit. See models/convert_to_tflite.py
for the one-time conversion script (already run -- models/drowsiness_cnn.tflite
is committed).
"""

import os
import json

import numpy as np
import cv2
from ai_edge_litert.interpreter import Interpreter

IMG_SIZE = 227

MODEL_PATH = os.path.join("models", "drowsiness_cnn.tflite")
LABELS_PATH = os.path.join("models", "labels.json")

# Haar cascade shipped with OpenCV -- used to find the driver's face before
# classifying. If no face is found, we don't classify at all (see predict()).
_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# The model's 9-way softmax output is bucketed into two semantic groups
# instead of reading just the raw "Drowsy" / "Non-Drowsy" neurons directly.
# Comparing only two raw logits was noisy: on many frames both neurons were
# weak/uncertain and whichever was marginally higher won by chance,
# regardless of what the image actually showed (e.g. wide-open eyes getting
# flagged as "Drowsy"). Summing each bucket's probability mass pulls in the
# model's much better-trained related classes (Openeye: 0.67/0.81
# precision/recall, SafeDriving: 0.97/0.83) as corroborating evidence,
# which is far more robust than trusting the weak Non-Drowsy neuron (0.52
# precision) alone.
DROWSY_BUCKET = ["Drowsy", "closed"]
NON_DROWSY_BUCKET = ["Non-Drowsy", "Openeye", "SafeDriving"]

# A hard 50/50 split still flips on noise near the boundary. Require the
# Drowsy bucket to clear this share of the two buckets' combined mass
# before actually reporting "Drowsy" -- otherwise default to Non-Drowsy.
# This deliberately trades a bit of Drowsy recall for far fewer false
# alarms on ordinary open-eyed frames, which is the safer direction for a
# driver-facing alert to err in.
DROWSY_DECISION_THRESHOLD = 0.62


class DrowsinessDetector:
    def __init__(self, model_path=MODEL_PATH, labels_path=LABELS_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"TFLite model not found at {model_path}. Run "
                f"models/convert_to_tflite.py against a trained "
                f"drowsiness_cnn.h5 first, or place drowsiness_cnn.tflite "
                f"directly in models/."
            )
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self._input_detail = self.interpreter.get_input_details()[0]
        self._output_detail = self.interpreter.get_output_details()[0]

        with open(labels_path) as f:
            self.classes = json.load(f)  # full 9-class list the model outputs

        missing = [c for c in DROWSY_BUCKET + NON_DROWSY_BUCKET if c not in self.classes]
        if missing:
            raise ValueError(f"labels.json is missing expected classes: {missing}")
        self.drowsy_indices = [self.classes.index(c) for c in DROWSY_BUCKET]
        self.non_drowsy_indices = [self.classes.index(c) for c in NON_DROWSY_BUCKET]

        # Final display risk map -- the app only ever emits these three labels.
        self.risk_map = {
            "Drowsy": "danger",
            "Non-Drowsy": "safe",
            "No Face Detected": "warning",
        }

    def _run_model(self, rgb_batch):
        """rgb_batch: float32 array shaped (1, 227, 227, 3), 0-255 range."""
        self.interpreter.set_tensor(self._input_detail["index"], rgb_batch)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self._output_detail["index"])[0]

    def _preprocess(self, bgr_image):
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
        arr = resized.astype("float32")
        return np.expand_dims(arr, axis=0)  # model has its own Rescaling layer

    def detect_face(self, bgr_frame):
        """Returns (x, y, w, h) of the largest detected face, or None."""
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1,
                                                minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        return max(faces, key=lambda f: f[2] * f[3])  # largest = most likely the driver

    def _crop_face(self, bgr_frame, face_box, pad_ratio=0.25):
        """Crops to the face box with modest padding. DDD training images
        are tight face close-ups, so keeping padding fairly small (vs. a
        looser 35% before) keeps live-webcam framing closer to what the
        model was actually trained on."""
        h_frame, w_frame = bgr_frame.shape[:2]
        x, y, w, h = face_box
        pad_x, pad_y = int(w * pad_ratio), int(h * pad_ratio)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w_frame, x + w + pad_x)
        y1 = min(h_frame, y + h + pad_y)
        crop = bgr_frame[y0:y1, x0:x1]
        return crop if crop.size else bgr_frame

    def predict(self, bgr_frame):
        """Runs the classifier on a single BGR frame (as returned by cv2).

        Returns a dict:
            {
              "label": "Drowsy" | "Non-Drowsy" | "No Face Detected",
              "confidence": float,       # 0-1, winning bucket's share
              "risk": "safe"|"warning"|"danger",
              "face_box": [x, y, w, h] | None,
              "no_face": bool,
              "drowsy_score": float,     # 0-1, for debugging/tuning
            }
        """
        face_box = self.detect_face(bgr_frame)

        # No face -> don't classify at all. Running the model on a random
        # full-frame image is what produced nonsense predictions before.
        if face_box is None:
            return {
                "label": "No Face Detected",
                "confidence": 0.0,
                "risk": "warning",
                "face_box": None,
                "no_face": True,
                "drowsy_score": 0.0,
            }

        region = self._crop_face(bgr_frame, face_box)
        batch = self._preprocess(region)
        preds = self._run_model(batch)

        drowsy_mass = float(sum(preds[i] for i in self.drowsy_indices))
        non_drowsy_mass = float(sum(preds[i] for i in self.non_drowsy_indices))
        total = drowsy_mass + non_drowsy_mass
        drowsy_score = drowsy_mass / total if total > 0 else 0.5

        if drowsy_score >= DROWSY_DECISION_THRESHOLD:
            label, confidence = "Drowsy", drowsy_score
        else:
            label, confidence = "Non-Drowsy", 1.0 - drowsy_score

        return {
            "label": label,
            "confidence": confidence,
            "risk": self.risk_map[label],
            "face_box": [int(v) for v in face_box],
            "no_face": False,
            "drowsy_score": drowsy_score,
        }


# Lazily-instantiated singleton so app.py can `from predict import get_detector`
_detector_instance = None


def get_detector():
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = DrowsinessDetector()
    return _detector_instance
