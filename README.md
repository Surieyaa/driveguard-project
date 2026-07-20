# DriveGuard — Driver Drowsiness Detection

A CNN-based driver monitoring app that classifies a driver's face as
**Drowsy** or **Non-Drowsy** from a video upload or a live browser webcam
feed, with color-coded alerts. Built to run comfortably on a free-tier host
(Render, 512MB RAM) by using a TFLite model instead of full TensorFlow.

## 1. Project structure

```
project/
├── train.py                    # trains the 9-class CNN (local/CLI)
├── predict.py                  # inference: loads .tflite, runs the app's logic
├── app.py                      # Flask app (upload + live routes)
├── requirements.txt            # LIGHTWEIGHT — what actually runs on Render
├── requirements-train.txt      # HEAVY — full TensorFlow, only for training locally
├── render.yaml                 # Render Blueprint (one-click deploy config)
├── dataset/                     # put Kaggle datasets here for training
├── models/
│   ├── drowsiness_cnn.tflite    # what the Flask app actually loads
│   ├── drowsiness_cnn.h5        # original Keras model (training artifact only)
│   ├── labels.json
│   ├── risk_map.json            # legacy reference; app hardcodes the current map
│   └── convert_to_tflite.py     # one-time .h5 -> .tflite conversion script
├── templates/
│   ├── base.html                # shared sidebar layout
│   ├── index.html
│   ├── upload.html
│   └── live.html
└── static/
    ├── style.css
    └── script.js
```

## 2. What changed recently (read this if predictions look wrong)

**Bug: wide-open eyes classified as "Drowsy."** Fixed by changing *how* the
binary decision is made in `predict.py`. The model has 9 output classes
internally, but earlier the app compared only the raw `Drowsy` and
`Non-Drowsy` neurons directly — on many frames both were weak/uncertain,
and whichever was marginally higher won essentially at random.

The fix buckets semantically related classes together and sums their
probability mass before deciding:

```python
DROWSY_BUCKET = ["Drowsy", "closed"]
NON_DROWSY_BUCKET = ["Non-Drowsy", "Openeye", "SafeDriving"]
DROWSY_DECISION_THRESHOLD = 0.62  # must clear this share to report "Drowsy"
```

This pulls in the model's much better-trained classes (`Openeye`:
0.67/0.81 precision/recall, `SafeDriving`: 0.97/0.83) as corroborating
evidence for "awake," instead of trusting the weak `Non-Drowsy` neuron
(0.52 precision) in isolation. The 0.62 threshold also deliberately biases
toward fewer false "Drowsy" alarms on ordinary frames. If you still see
false positives/negatives, `DROWSY_DECISION_THRESHOLD` in `predict.py` is
the first thing to tune — raise it to reduce false "Drowsy" alarms further,
lower it to make the app more sensitive to real drowsiness.

**No face → no prediction at all**, instead of running the classifier on
whatever's in frame (background, an empty room, etc.), which is what
produced nonsense high-confidence results before. This is rendered as a
red "WARNING" state (`no_face: true` in the API response) — distinct from
a normal driving warning, since the system genuinely can't verify the
driver's state without a face to read.

**Runtime switched from full TensorFlow to TFLite.** `predict.py` no
longer imports `tensorflow` at all — it loads `models/drowsiness_cnn.tflite`
via the `ai-edge-litert` package (~20MB installed, vs. TensorFlow's
~1.5GB). This is what makes the app fit inside Render's free-tier 512MB
RAM limit. Verified: the app runs correctly even with `tensorflow`
completely uninstalled.

## 3. Local setup (run the Flask app)

```bash
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. The trained `.tflite` model is already
included in `models/`, so this works immediately — no training required.

## 4. Retraining (optional — only if you want to improve the model)

Training needs full TensorFlow, which is **not** in `requirements.txt` on
purpose (see above). Use the separate training requirements file, ideally
in its own virtual environment or in the accompanying Colab notebook:

```bash
pip install -r requirements-train.txt

# put the Kaggle datasets under dataset/DDD and dataset/Thesis_dataset2
python train.py --ddd_dir dataset/DDD --thesis_dir dataset/Thesis_dataset2 --epochs 25

# convert the new .h5 to the .tflite the Flask app actually uses
python models/convert_to_tflite.py
```

Then restart `python app.py` (or redeploy) to pick up the new model.

## 5. Deploying to Render (free tier, <512MB)

**Option A — Blueprint (one click):**
1. Push this repo to GitHub (see below if you haven't already).
2. In the Render dashboard: New → Blueprint → connect your repo. Render
   reads `render.yaml` automatically and configures everything.
3. Deploy. First build takes a couple of minutes.

**Option B — manual web service:**
1. Render dashboard → New → Web Service → connect your repo.
2. Runtime: Python 3
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
5. Instance type: Free
6. Deploy.

**Notes on the free tier:**
- Render's free-tier disk is **ephemeral** — uploaded videos and annotated
  output videos in `uploads/` / `outputs/` will disappear on restart or
  redeploy. Fine for demos; if you need persistence, add a Render Disk or
  external storage (S3, etc.) — not included here to keep this deployable
  at zero cost.
- Free-tier instances spin down after inactivity and take ~30-60s to wake
  on the next request — the first load after idle time will feel slow,
  that's expected, not a bug.
- `--workers 1` is intentional: more gunicorn workers each load their own
  copy of the model into memory, which can blow past 512MB. Keep it at 1
  unless you upgrade the instance plan.

## 6. Pushing to GitHub

```bash
git init
git add .
git commit -m "DriveGuard: CNN driver drowsiness detection with Flask web app"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

`.gitignore` already excludes `venv/`, `__pycache__/`, and uploaded/output
video files, so you won't accidentally commit those.

## 7. Alert / risk logic

| Label | Risk | Color |
|---|---|---|
| Non-Drowsy | safe | green |
| Drowsy | danger | red |
| No Face Detected | warning | red (visually treated as urgent) |

- **Video upload:** an alarm event is logged once `danger` persists for 5
  consecutive analyzed frames (`DANGER_STREAK_THRESHOLD` in `app.py`).
- **Live monitor:** the on-screen alarm banner + beep trigger once 3
  consecutive polled frames come back `danger` (`DANGER_STREAK_TO_ALARM`
  in `script.js`).
