<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:6a5cf6,100:d24bf0&height=200&section=header&text=DriveGuard&fontSize=60&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Driver%20Drowsiness%20Detection%20%E2%80%A2%20CNN%20%2B%20Flask&descAlignY=58&descSize=18" width="100%"/>

<img src="https://readme-typing-svg.demolab.com/?font=Sora&size=20&duration=3000&pause=1000&color=6A5CF6&center=true&vCenter=true&width=600&lines=Keep+your+eyes+on+the+road.;Let+DriveGuard+watch+your+eyes.;Live+webcam+%2B+video+upload+detection.;CNN+trained+on+40%2C000%2B+driver+images." alt="Typing SVG" />

<br/>

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-driveguard--p6ns.onrender.com-6a5cf6?style=for-the-badge)](https://driveguard-p6ns.onrender.com/)

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=flat-square&logo=flask&logoColor=white)
![TFLite](https://img.shields.io/badge/TensorFlow_Lite-Inference-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Face_Detection-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Render](https://img.shields.io/badge/Deployed_on-Render-46E3B7?style=flat-square&logo=render&logoColor=white)
![RAM](https://img.shields.io/badge/RAM_footprint-%3C512MB-10b981?style=flat-square)

</div>

---

## ✨ What it does

DriveGuard watches a driver's face — via live webcam or an uploaded video —
and classifies their state as **Drowsy** or **Non-Drowsy** in real time,
raising a color-coded, animated alert before drowsiness becomes dangerous.

<div align="center">
<img src="docs/screenshots/home.png" alt="DriveGuard homepage — glassmorphic Aurora Pulse UI" width="92%"/>
</div>

<div align="center"><sub>The "Aurora Pulse" UI — drifting gradient blobs, glass sidebar, scroll-triggered entrance animations.</sub></div>

<br/>

|  | |
|---|---|
| 🎥 **Live Webcam Monitor** | Browser captures frames via `getUserMedia`, streams them to the model, draws a live bounding box + confidence ring, and sounds an alarm on sustained danger |
| ⇧ **Video Upload Analysis** | Frame-by-frame detection on any driving clip, returned as an annotated video with a class-distribution breakdown and alarm timestamps |
| 🚫 **No-face handling** | If no face is detected, the model doesn't guess — it flags a red "warning" state instead of hallucinating a class on background/empty frames |
| ⚡ **Featherweight inference** | Runs on TensorFlow **Lite** (`ai-edge-litert`), not full TensorFlow — the whole stack fits inside Render's free-tier 512MB RAM |

---

## 🧠 How the model decides

The underlying CNN outputs 9 raw classes (227×227 RGB input), but the app
deliberately narrows this to a **bucketed binary decision** for reliability:

```python
DROWSY_BUCKET      = ["Drowsy", "closed"]
NON_DROWSY_BUCKET  = ["Non-Drowsy", "Openeye", "SafeDriving"]
DROWSY_DECISION_THRESHOLD = 0.62
```

Instead of trusting two raw (noisy) neurons directly, related classes are
summed together — pulling in the model's best-performing signals
(`SafeDriving`: 97% precision, `Openeye`: 81% recall) as corroborating
evidence for "awake," which is far more robust than reading the weak
`Non-Drowsy` neuron alone.

<details>
<summary><b>📊 Full training results (click to expand)</b></summary>

<br/>

Trained on **41,793 images** combining the Kaggle Driver Drowsiness Dataset
(DDD) and Thesis_dataset2, with class-weighted training to offset severe
class imbalance across the 9 source classes.

| Class | Precision | Recall |
|---|---|---|
| SafeDriving | 0.97 | 0.83 |
| Distracted | 0.93 | 0.96 |
| Yawn | 0.72 | 1.00 |
| closed | 0.75 | 0.60 |
| Openeye | 0.67 | 0.81 |
| Non-Drowsy | 0.52 | 0.90 |
| DangerousDriving | 0.54 | 0.99 |
| Drowsy | 0.84 | 0.26 |
| Drinking | 0.17 | 0.03 |

**Overall validation accuracy: 61%.** `Drowsy` recall and `Drinking` are the
weakest classes — more targeted training data would help most. The app's
bucket-and-threshold decision layer (above) is a mitigation for the
`Drowsy`/`Non-Drowsy` boundary specifically, not a fix for the underlying
data imbalance.

</details>

---

## 🚀 Try it live

**[driveguard-p6ns.onrender.com →](https://driveguard-p6ns.onrender.com/)**

> Hosted on Render's free tier — the instance spins down after inactivity,
> so the first load after idle time can take 30–60s to wake up. That's
> normal, not a bug.

---

## 🛠️ Run it locally

```bash
git clone https://github.com/Surieyaa/driveguard-project.git
cd driveguard-project

python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` — the trained `.tflite` model ships with the
repo, so this works immediately with no training required.

<details>
<summary><b>🎓 Retraining the model (click to expand)</b></summary>

<br/>

Training needs full TensorFlow, kept out of `requirements.txt` on purpose
(that's what keeps the deployed app under 512MB). Use the separate
training requirements instead:

```bash
pip install -r requirements-train.txt

# put the Kaggle datasets under dataset/DDD and dataset/Thesis_dataset2
python train.py --ddd_dir dataset/DDD --thesis_dir dataset/Thesis_dataset2 --epochs 25

# convert the new .h5 to the lightweight .tflite the Flask app actually uses
python models/convert_to_tflite.py
```

Or use the included Colab notebook (`driver_drowsiness_detection.ipynb`)
for GPU-accelerated training with the same pipeline.

</details>

<details>
<summary><b>☁️ Deploying your own copy to Render (click to expand)</b></summary>

<br/>

**Option A — Blueprint (one click):** Render dashboard → New → Blueprint →
connect this repo. `render.yaml` configures everything automatically.

**Option B — manual:**
1. Render dashboard → New → Web Service → connect your repo
2. Build command: `pip install -r requirements.txt`
3. Start command: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
4. Instance type: Free

`--workers 1` is intentional — more workers each load their own copy of
the model into memory, which can exceed the free tier's RAM limit.

</details>

---

## 📁 Project structure

```
project/
├── train.py                    # trains the 9-class CNN (local/CLI)
├── predict.py                  # inference: loads .tflite, bucketed decision logic
├── app.py                      # Flask app (upload + live routes)
├── requirements.txt            # lightweight — what actually runs on Render
├── requirements-train.txt      # heavy — full TensorFlow, training only
├── render.yaml                 # Render Blueprint config
├── models/
│   ├── drowsiness_cnn.tflite    # what the Flask app loads
│   ├── drowsiness_cnn.h5        # original Keras model (training artifact)
│   ├── labels.json
│   └── convert_to_tflite.py     # .h5 → .tflite conversion script
├── templates/                   # base.html + index/upload/live (Jinja)
└── static/                      # Aurora Pulse theme: style.css + script.js
```

---

## 🚦 Alert logic

| Label | Risk | Color |
|---|---|---|
| Non-Drowsy | safe | 🟢 green |
| Drowsy | danger | 🔴 red |
| No Face Detected | warning | 🔴 red *(treated as urgent)* |

- **Video upload:** alarm event logged once `danger` persists for 5
  consecutive analyzed frames
- **Live monitor:** on-screen alarm banner + audible beep trigger once 3
  consecutive polled frames come back `danger`

---

<div align="center">
<sub>Built for research &amp; portfolio use · not a certified safety device</sub>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:d24bf0,100:6a5cf6&height=100&section=footer" width="100%"/>
</div>
