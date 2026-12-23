const $ = (selector) => document.querySelector(selector);
const video = $("#camera-video");
const canvas = $("#practice-canvas");
const context = canvas.getContext("2d");
const cameraButton = $("#camera-button");
const microphoneButton = $("#microphone-button");
const cameraPlaceholder = $("#camera-placeholder");
const liveBadge = $("#live-badge");
const statusText = $("#connection-status");
const targetSelect = $("#mudra-target");
const saInput = $("#sa-frequency");
const resetButton = $("#reset-button");
const sessionId = crypto.randomUUID
  ? crypto.randomUUID()
  : `${Date.now()}-${Math.random().toString(36).slice(2)}`;

let cameraStream = null;
let audioContext = null;
let microphoneStream = null;
let animationTimer = null;
let busy = false;
let lastFeedbackImage = null;
let pitchFrequency = null;
let cameraActive = false;
let practicePendingSeconds = 0;
let aramandiPendingSeconds = 0;
let lastPracticeTick = 0;
let lastAramandiState = false;
let flushingPractice = false;

function csrfHeaders() {
  return { "X-CSRFToken": document.querySelector('meta[name="csrf-token"]').content };
}

function setStatus(message, connected = false) {
  statusText.textContent = message;
  const dot = $(".session-live-pill .status-dot, .connection-pill .status-dot");
  if (dot) dot.style.background = connected ? "#45a773" : "#9a8bb5";
}

function setState(id, label, kind = "neutral") {
  const element = $(`#${id}`);
  element.textContent = label;
  element.className = `feedback-state ${kind}`;
}

function setFeedback(data) {
  $("#mudra-value").textContent = data.mudra;
  $("#mudra-detail").textContent = data.target_mudra
    ? `${Math.round(data.confidence * 100)}% model confidence · target ${data.target_mudra}`
    : `${Math.round(data.confidence * 100)}% model confidence · select a target to compare`;
  const mudraKind = data.mudra_matches === true ? "good"
    : data.mudra_matches === false ? "bad"
    : data.mudra === "UNCERTAIN" || data.mudra === "NO HAND DETECTED" ? "warn" : "neutral";
  setState("mudra-state", data.mudra_status, mudraKind);

  $("#expression-value").textContent = data.expression.label;
  $("#expression-detail").textContent = `Approximate cue · ${Math.round(data.expression.confidence * 100)}% heuristic score`;
  setState("expression-state", data.expression.label === "No face detected" ? "NO FACE" : "ESTIMATE", data.expression.label === "No face detected" ? "warn" : "neutral");

  $("#posture-value").textContent = data.posture.message;
  $("#posture-detail").textContent = "Shoulder, hip and torso alignment estimate";
  setState("posture-state", data.posture.ok ? "STEADY" : "ADJUST", data.posture.ok ? "good" : "warn");

  $("#aramandi-value").textContent = data.aramandi.message;
  $("#aramandi-detail").textContent = data.aramandi.knee_angles
    ? `Knee angles ${Math.round(data.aramandi.knee_angles[0])}° / ${Math.round(data.aramandi.knee_angles[1])}°`
    : "Keep your full body in the camera view";
  $("#aramandi-state").textContent = `${data.aramandi.seconds.toFixed(1)}s`;
  $("#aramandi-state").className = `feedback-state ${data.aramandi.ok ? "good" : "warn"}`;

  if (data.pitch) {
    $("#pitch-value").textContent = `${data.pitch.swara} · ${data.pitch.frequency} Hz`;
    $("#pitch-detail").textContent = `${data.pitch.cents > 0 ? "+" : ""}${data.pitch.cents} cents from note`;
    setState("pitch-state", data.pitch.in_tune ? "IN TUNE" : "ADJUST", data.pitch.in_tune ? "good" : "warn");
  }

  const now = performance.now();
  if (lastPracticeTick && cameraActive) {
    const elapsed = Math.min((now - lastPracticeTick) / 1000, 2);
    practicePendingSeconds += elapsed;
    if (lastAramandiState) aramandiPendingSeconds += elapsed;
  }
  lastPracticeTick = now;
  lastAramandiState = data.aramandi.ok;
  if (practicePendingSeconds >= 30) flushPracticeTime();
}

async function flushPracticeTime() {
  if (flushingPractice || practicePendingSeconds < 1) return;
  flushingPractice = true;
  const seconds = Math.min(60, Math.floor(practicePendingSeconds));
  const aramandiSeconds = Math.min(seconds, Math.floor(aramandiPendingSeconds));
  practicePendingSeconds -= seconds;
  aramandiPendingSeconds = Math.max(0, aramandiPendingSeconds - aramandiSeconds);
  try {
    const response = await fetch("/api/practice/log", {
      method: "POST",
      headers: { ...csrfHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ seconds, aramandi_seconds: aramandiSeconds }),
      keepalive: !cameraActive,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not save practice time.");
  } catch (error) {
    practicePendingSeconds += seconds;
    aramandiPendingSeconds += aramandiSeconds;
    if (cameraActive) showError("practice-notice", error.message);
  } finally {
    flushingPractice = false;
  }
}

function estimatePitch(samples, sampleRate) {
  let energy = 0;
  for (let i = 0; i < samples.length; i += 1) energy += samples[i] * samples[i];
  if (Math.sqrt(energy / samples.length) < 0.012) return null;

  const minLag = Math.floor(sampleRate / 1000);
  const maxLag = Math.min(Math.floor(sampleRate / 70), Math.floor(samples.length / 2));
  let bestLag = -1;
  let bestScore = 0;
  for (let lag = minLag; lag <= maxLag; lag += 1) {
    let correlation = 0;
    for (let i = 0; i < samples.length - lag; i += 1) {
      correlation += samples[i] * samples[i + lag];
    }
    const score = correlation / (samples.length - lag);
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }
  return bestLag > 0 ? sampleRate / bestLag : null;
}

async function startMicrophone() {
  try {
    microphoneStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioContext = new AudioContext();
    const source = audioContext.createMediaStreamSource(microphoneStream);
    const analyser = audioContext.createAnalyser();
    analyser.fftSize = 4096;
    source.connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    const samplePitch = () => {
      if (!audioContext) return;
      analyser.getFloatTimeDomainData(samples);
      pitchFrequency = estimatePitch(samples, audioContext.sampleRate);
      if (!pitchFrequency) {
        $("#pitch-value").textContent = "Sing a steady note";
        $("#pitch-detail").textContent = "Listening for a clear fundamental pitch.";
        setState("pitch-state", "LISTENING", "neutral");
      }
      window.setTimeout(samplePitch, 180);
    };
    microphoneButton.classList.add("active");
    microphoneButton.innerHTML = "<span>♫</span> Disable pitch guide";
    $("#pitch-value").textContent = "Listening for a note";
    $("#pitch-detail").textContent = "Sing a steady note to see your Swara.";
    setState("pitch-state", "LISTENING", "neutral");
    samplePitch();
  } catch (error) {
    showError("studio-notice", `Could not enable the microphone: ${error.message}`);
  }
}

function stopMicrophone() {
  if (audioContext) audioContext.close();
  if (microphoneStream) microphoneStream.getTracks().forEach((track) => track.stop());
  audioContext = null;
  microphoneStream = null;
  pitchFrequency = null;
  microphoneButton.classList.remove("active");
  microphoneButton.innerHTML = "<span>♫</span> Enable pitch guide";
  $("#pitch-value").textContent = "Microphone off";
  $("#pitch-detail").textContent = "Enable the pitch guide to get started.";
  setState("pitch-state", "OPTIONAL");
}

async function processFrame() {
  if (!cameraActive) return;
  if (!busy && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    busy = true;
    try {
      const capture = document.createElement("canvas");
      capture.width = 640;
      capture.height = Math.round(640 * video.videoHeight / video.videoWidth) || 480;
      const captureContext = capture.getContext("2d");
      captureContext.translate(capture.width, 0);
      captureContext.scale(-1, 1);
      captureContext.drawImage(video, 0, 0, capture.width, capture.height);
      const blob = await new Promise((resolve) => capture.toBlob(resolve, "image/jpeg", 0.78));
      if (!blob) throw new Error("Could not capture a camera frame.");

      const form = new FormData();
      form.append("frame", blob, "frame.jpg");
      form.append("session_id", sessionId);
      form.append("target_mudra", targetSelect.value);
      form.append("sa_frequency", saInput.value);
      form.append("pitch_frequency", pitchFrequency || "");
      form.append("timestamp", (performance.now() / 1000).toString());
      const response = await fetch("/api/frame", {
        method: "POST",
        headers: csrfHeaders(),
        body: form,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not analyze this frame.");
      setFeedback(data);
      lastFeedbackImage = new Image();
      lastFeedbackImage.src = `data:image/jpeg;base64,${data.image}`;
      await lastFeedbackImage.decode();
      canvas.width = lastFeedbackImage.naturalWidth;
      canvas.height = lastFeedbackImage.naturalHeight;
      $(".camera-stage").style.aspectRatio = `${canvas.width} / ${canvas.height}`;
      context.drawImage(lastFeedbackImage, 0, 0, canvas.width, canvas.height);
      setStatus("Live guidance active", true);
    } catch (error) {
      setStatus(error.message);
    } finally {
      busy = false;
    }
  }
  animationTimer = window.setTimeout(processFrame, 180);
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("Camera access needs a secure browser context (localhost or HTTPS).");
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = cameraStream;
    await video.play();
    cameraActive = true;
    practicePendingSeconds = 0;
    aramandiPendingSeconds = 0;
    lastPracticeTick = performance.now();
    lastAramandiState = false;
    cameraPlaceholder.classList.add("hidden");
    $("#camera-hint").classList.add("hidden");
    liveBadge.classList.add("live");
    liveBadge.innerHTML = "<span></span> LIVE";
    cameraButton.innerHTML = "<span>■</span> Stop camera";
    resetButton.classList.remove("hidden");
    setStatus("Starting live guidance…", true);
    animationTimer = window.setTimeout(processFrame, 100);
  } catch (error) {
    setStatus(`Could not start camera: ${error.message}`);
  }
}

async function stopCamera() {
  cameraActive = false;
  window.clearTimeout(animationTimer);
  lastPracticeTick = 0;
  await flushPracticeTime();
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
  cameraStream = null;
  context.clearRect(0, 0, canvas.width, canvas.height);
  canvas.width = 640;
  canvas.height = 480;
  cameraPlaceholder.classList.remove("hidden");
  $("#camera-hint").classList.remove("hidden");
  liveBadge.classList.remove("live");
  liveBadge.innerHTML = "<span></span> CAMERA OFF";
  cameraButton.innerHTML = "<span>◉</span> Start camera";
  resetButton.classList.add("hidden");
  setStatus("Camera off");
}

function showError(selector, message) {
  const element = $(`#${selector}`);
  element.textContent = message;
  element.classList.add("error");
}

async function loadClasses() {
  try {
    const response = await fetch("/api/classes", { headers: csrfHeaders() });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load the mudra list.");
    for (const group of data.groups) {
      if (!group.classes.length) continue;
      const optgroup = document.createElement("optgroup");
      optgroup.label = group.name;
      for (const name of group.classes) {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = name;
        optgroup.append(option);
      }
      targetSelect.append(optgroup);
    }
    const requestedTarget = new URLSearchParams(window.location.search).get("target");
    if (requestedTarget) {
      const targetIsAvailable = [...targetSelect.options].some(
        (option) => option.value === requestedTarget,
      );
      if (targetIsAvailable) {
        targetSelect.value = requestedTarget;
      } else {
        $("#practice-notice").classList.remove("hidden");
        showError(
          "practice-notice",
          "This Hasta is not trained for live recognition yet; it remains available in the learning guide.",
        );
      }
    }
    setStatus("Practice studio ready");
  } catch (error) {
    setStatus(error.message);
  }
}

function renderVideoSummary(data) {
  const result = $("#video-results");
  result.innerHTML = "";
  const heading = document.createElement("div");
  heading.className = "result-heading";
  heading.textContent = `Practice summary · ${data.sampled_frames} sampled frames`;
  result.append(heading);

  const metrics = [
    ["Video duration", `${Math.floor(data.duration_seconds / 60)}m ${data.duration_seconds % 60}s`],
    ["Aramandi time", `${data.aramandi_seconds}s`],
    ["Aramandi position", `${data.aramandi_pass_percent}%`],
    ["Posture alignment", `${data.posture_pass_percent}%`],
    ["Average mudra confidence", `${Math.round(data.average_mudra_confidence * 100)}%`],
  ];
  if (data.mudra_match_percent !== null) {
    metrics.push(["Target mudra match", `${data.mudra_match_percent}%`]);
  }
  const grid = document.createElement("div");
  grid.className = "result-grid";
  for (const [label, value] of metrics) {
    const metric = document.createElement("div");
    metric.className = "result-metric";
    const strong = document.createElement("strong");
    strong.textContent = value;
    const caption = document.createElement("span");
    caption.textContent = label;
    metric.append(strong, caption);
    grid.append(metric);
  }
  result.append(grid);

  const mudras = document.createElement("p");
  mudras.className = "result-note";
  mudras.textContent = `Most detected mudras: ${data.mudras.map(([name, count]) => `${name} (${count})`).join(", ") || "none"}`;
  const rasas = document.createElement("p");
  rasas.className = "result-note";
  rasas.textContent = `Expression estimates: ${data.navarasa.map(([name, count]) => `${name} (${count})`).join(", ") || "no faces detected"}`;
  const note = document.createElement("p");
  note.className = "result-note";
  note.textContent = data.note;
  result.append(mudras, rasas, note);
  result.classList.remove("hidden");
}

$("#camera-button").addEventListener("click", () => {
  if (cameraActive) stopCamera();
  else startCamera();
});

microphoneButton.addEventListener("click", () => {
  if (microphoneStream) stopMicrophone();
  else startMicrophone();
});

resetButton.addEventListener("click", async () => {
  try {
    const response = await fetch("/api/reset", {
      method: "POST",
      headers: { ...csrfHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not reset the timer.");
    $("#aramandi-value").textContent = "Timer reset";
    $("#aramandi-state").textContent = "0.0s";
    $("#aramandi-state").className = "feedback-state neutral";
    setStatus("Aramandi timer reset", true);
  } catch (error) {
    setStatus(error.message);
  }
});

$("#video-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) {
    $("#upload-title").textContent = file.name;
    $("#upload-caption").textContent = `${(file.size / (1024 * 1024)).toFixed(1)} MB`;
  }
});

const dropZone = $(".drop-zone");
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragover");
  const file = event.dataTransfer.files[0];
  if (file) {
    $("#video-file").files = event.dataTransfer.files;
    $("#upload-title").textContent = file.name;
    $("#upload-caption").textContent = `${(file.size / (1024 * 1024)).toFixed(1)} MB`;
  }
});

$("#video-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("#video-file").files[0];
  if (!file) return;
  const button = $("#analyze-button");
  const uploadStatus = $("#upload-status");
  button.disabled = true;
  button.textContent = "Analyzing frames…";
  uploadStatus.classList.remove("error");
  uploadStatus.textContent = "Analysis runs locally. Longer recordings may take a few minutes.";
  $("#video-results").classList.add("hidden");
  try {
    const form = new FormData();
    form.append("video", file);
    form.append("target_mudra", targetSelect.value);
    const response = await fetch("/api/video", {
      method: "POST",
      headers: csrfHeaders(),
      body: form,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Video analysis failed.");
    renderVideoSummary(data);
    uploadStatus.textContent = "Video analysis complete.";
  } catch (error) {
    uploadStatus.textContent = error.message;
    uploadStatus.classList.add("error");
  } finally {
    button.disabled = false;
    button.innerHTML = 'Analyze video <span>→</span>';
  }
});

window.addEventListener("beforeunload", () => {
  stopCamera();
  stopMicrophone();
});

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") flushPracticeTime();
});

loadClasses();
