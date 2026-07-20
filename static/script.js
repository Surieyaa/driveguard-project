/* =========================================================================
   DriveGuard front-end logic
   - Global: scroll entrance animation, button ripple
   - Upload page: dropzone validation + submit state + progress bar
   - Live page: webcam capture loop -> /predict_frame -> canvas overlay
   ========================================================================= */

/* ------------------------------ Global ---------------------------------- */
(function initScrollEntrance() {
  const targets = document.querySelectorAll("[data-animate]");
  if (!targets.length || !("IntersectionObserver" in window)) {
    targets.forEach((el) => el.classList.add("in-view"));
    return;
  }
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("in-view");
          io.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.15 }
  );
  targets.forEach((el) => io.observe(el));
})();

(function initButtonRipple() {
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".btn");
    if (!btn) return;
    const rect = btn.getBoundingClientRect();
    const ripple = document.createElement("span");
    const size = Math.max(rect.width, rect.height);
    ripple.className = "ripple";
    ripple.style.width = ripple.style.height = size + "px";
    ripple.style.left = e.clientX - rect.left - size / 2 + "px";
    ripple.style.top = e.clientY - rect.top - size / 2 + "px";
    btn.appendChild(ripple);
    ripple.addEventListener("animationend", () => ripple.remove());
  });
})();

/* ---------------------------- Upload page ------------------------------ */
(function initUploadPage() {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const filenameDisplay = document.getElementById("filename-display");
  const form = document.getElementById("upload-form");
  const submitBtn = document.getElementById("submit-btn");

  if (!dropzone || !fileInput) return;

  const ALLOWED_EXT = ["mp4", "avi", "mov", "mkv", "webm"];

  function showFile(file) {
    if (!file) return;
    const ext = file.name.split(".").pop().toLowerCase();
    if (!ALLOWED_EXT.includes(ext)) {
      filenameDisplay.textContent = `✕ Unsupported file type: .${ext}`;
      filenameDisplay.style.color = "var(--danger)";
      fileInput.value = "";
      return;
    }
    const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
    filenameDisplay.textContent = `✓ ${file.name} (${sizeMB} MB)`;
    filenameDisplay.style.color = "var(--scan)";
  }

  fileInput.addEventListener("change", () => showFile(fileInput.files[0]));

  ["dragenter", "dragover"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) {
      fileInput.files = e.dataTransfer.files;
      showFile(file);
    }
  });

  if (form) {
    form.addEventListener("submit", () => {
      if (!fileInput.files.length) return;
      submitBtn.disabled = true;
      submitBtn.textContent = "⏳ Analyzing video…";
      const progress = document.getElementById("progress-track");
      if (progress) progress.classList.add("show");
    });
  }
})();

/* ----------------------------- Live page -------------------------------- */
(function initLivePage() {
  const video = document.getElementById("webcam");
  const overlay = document.getElementById("overlay");
  if (!video || !overlay) return;

  const startBtn = document.getElementById("start-btn");
  const stopBtn = document.getElementById("stop-btn");
  const streamLed = document.getElementById("stream-led");
  const streamStatusText = document.getElementById("stream-status-text");
  const alarmBanner = document.getElementById("alarm-banner");

  const statLabel = document.getElementById("stat-label");
  const statRisk = document.getElementById("stat-risk");
  const statFrames = document.getElementById("stat-frames");
  const confRing = document.getElementById("conf-ring");
  const confText = document.getElementById("conf-text");

  const ctx = overlay.getContext("2d");
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  const RISK_COLORS = { safe: "#2dd4a7", warning: "#ff9f1c", danger: "#ff4757" };
  const CAPTURE_INTERVAL_MS = 800; // ~1.25 fps to keep server load reasonable
  const DANGER_STREAK_TO_ALARM = 3;

  let stream = null;
  let loopHandle = null;
  let framesAnalyzed = 0;
  let dangerStreak = 0;
  let audioCtx = null;

  function beep() {
    try {
      audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "square";
      osc.frequency.value = 880;
      gain.gain.setValueAtTime(0.15, audioCtx.currentTime);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.25);
    } catch (e) { /* audio not available, ignore */ }
  }

  function resizeCanvases() {
    const rect = video.getBoundingClientRect();
    overlay.width = rect.width;
    overlay.height = rect.height;
  }
  window.addEventListener("resize", resizeCanvases);

  async function startCamera() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
      video.srcObject = stream;
      await video.play();
      resizeCanvases();
      captureCanvas.width = video.videoWidth || 640;
      captureCanvas.height = video.videoHeight || 480;

      streamLed.closest(".model-pill").classList.add("good");
      streamStatusText.textContent = "STREAM ACTIVE";
      startBtn.disabled = true;
      stopBtn.disabled = false;
      document.getElementById("cam-wrap").classList.add("streaming");

      loopHandle = setInterval(captureAndSend, CAPTURE_INTERVAL_MS);
    } catch (err) {
      alert("Could not access webcam: " + err.message);
    }
  }

  function stopCamera() {
    if (loopHandle) clearInterval(loopHandle);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
    streamLed.closest(".model-pill").classList.remove("good");
    streamStatusText.textContent = "STREAM OFFLINE";
    startBtn.disabled = false;
    stopBtn.disabled = true;
    document.getElementById("cam-wrap").classList.remove("streaming");
    alarmBanner.classList.remove("show");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  async function captureAndSend() {
    if (!video.videoWidth) return;
    captureCanvas.width = video.videoWidth;
    captureCanvas.height = video.videoHeight;
    captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.7);

    try {
      const res = await fetch("/predict_frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl }),
      });
      const data = await res.json();
      if (data.error) {
        console.warn("predict_frame error:", data.error);
        return;
      }
      framesAnalyzed += 1;
      statFrames.textContent = framesAnalyzed;
      renderResult(data);
    } catch (err) {
      console.warn("Frame prediction failed:", err);
    }
  }

  function renderResult(data) {
    const { label, confidence, risk, face_box, no_face } = data;
    // No face detected renders in red (like "danger") even though its risk
    // value is "warning" -- it's a more urgent visual state than a normal
    // warning, since we can't verify the driver's state at all.
    const colorClass = no_face ? "danger" : risk;
    const color = RISK_COLORS[colorClass] || "#4fd1ff";

    statLabel.textContent = label;
    statLabel.className = "value " + colorClass;
    statRisk.textContent = risk.toUpperCase();
    statRisk.className = "value " + colorClass;
    [statLabel.closest(".stat-card"), statRisk.closest(".stat-card")].forEach((card) => {
      if (!card) return;
      card.classList.remove("updated");
      void card.offsetWidth; // restart animation
      card.classList.add("updated");
    });

    const pct = Math.round(confidence * 100);
    const circumference = 377; // 2 * PI * r(60)
    confRing.setAttribute("stroke-dashoffset", String(circumference * (1 - confidence)));
    confRing.setAttribute("stroke", color);
    confText.textContent = pct + "%";

    // draw overlay box, scaling from capture resolution to displayed size
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (face_box) {
      const scaleX = overlay.width / captureCanvas.width;
      const scaleY = overlay.height / captureCanvas.height;
      const [x, y, w, h] = face_box;
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.shadowColor = color;
      ctx.shadowBlur = 12;
      ctx.strokeRect(x * scaleX, y * scaleY, w * scaleX, h * scaleY);
      ctx.shadowBlur = 0;

      const text = `${label} ${pct}%`;
      ctx.font = "600 15px 'JetBrains Mono', monospace";
      const textWidth = ctx.measureText(text).width;
      const boxX = x * scaleX;
      const boxY = Math.max(y * scaleY - 26, 4);
      ctx.fillStyle = color;
      ctx.fillRect(boxX, boxY, textWidth + 14, 22);
      ctx.fillStyle = "#06131c";
      ctx.fillText(text, boxX + 7, boxY + 16);
    }

    if (risk === "danger") {
      dangerStreak += 1;
    } else {
      dangerStreak = 0;
      alarmBanner.classList.remove("show");
    }
    if (dangerStreak >= DANGER_STREAK_TO_ALARM) {
      alarmBanner.classList.add("show");
      beep();
    }
  }

  startBtn.addEventListener("click", startCamera);
  stopBtn.addEventListener("click", stopCamera);
  window.addEventListener("beforeunload", stopCamera);
})();
