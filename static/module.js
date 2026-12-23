const modulePage = document.querySelector(".module-page");

if (modulePage) {
  const moduleName = modulePage.dataset.module;
  const endpoint = modulePage.dataset.endpoint;
  const video = modulePage.querySelector(".module-video");
  const canvas = modulePage.querySelector(".module-canvas");
  const context = canvas.getContext("2d");
  const placeholder = modulePage.querySelector(".module-placeholder");
  const status = modulePage.querySelector(".camera-status");
  const errorMessage = modulePage.querySelector(".module-error");
  const startButton = modulePage.querySelector(".start-camera");
  const stopButton = modulePage.querySelector(".stop-camera");
  const targetSelect = modulePage.querySelector(".hasta-target");
  const captureCanvas = document.createElement("canvas");
  const captureContext = captureCanvas.getContext("2d");
  const FRAME_INTERVAL_MS = 100;
  const NAVARASA_STABLE_FRAMES = 3;
  const cameraPicker = document.createElement("label");
  cameraPicker.className = "module-target";
  cameraPicker.hidden = true;
  const cameraPickerLabel = document.createElement("span");
  cameraPickerLabel.textContent = "Camera";
  const cameraPickerSelect = document.createElement("select");
  cameraPickerSelect.setAttribute("aria-label", "Select camera");
  cameraPicker.append(cameraPickerLabel, cameraPickerSelect);
  modulePage.querySelector(".module-controls").before(cameraPicker);
  let stream = null;
  let frameTimer = null;
  let requestPending = false;
  let active = false;
  let cameraRequestId = 0;
  let overlayRequestId = 0;
  let navarasaCandidate = null;
  let navarasaCandidateFrames = 0;
  let stableNavarasa = null;

  function releaseStream(cameraStream) {
    if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  }

  function cameraErrorMessage(error) {
    switch (error.name) {
      case "NotAllowedError":
      case "SecurityError":
        return "Camera permission was denied. Allow camera access for this site in your browser settings, then try again.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No webcam is available. Connect or enable a camera, then try again.";
      case "NotReadableError":
      case "TrackStartError":
        return "The webcam could not be opened. Close other apps using it and try again.";
      case "OverconstrainedError":
        return "The selected camera could not use the requested settings. Choose another camera and try again.";
      default:
        return `Could not start camera: ${error.message || "An unexpected camera error occurred."}`;
    }
  }

  async function updateCameraOptions() {
    if (!navigator.mediaDevices?.enumerateDevices) return;

    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(
      (device) => device.kind === "videoinput",
    );
    const currentDeviceId = stream?.getVideoTracks()[0]?.getSettings().deviceId;
    cameraPickerSelect.replaceChildren();

    const defaultOption = document.createElement("option");
    defaultOption.value = "";
    defaultOption.textContent = "Browser default camera";
    cameraPickerSelect.append(defaultOption);
    cameras.forEach((camera, index) => {
      const option = document.createElement("option");
      option.value = camera.deviceId;
      option.textContent = camera.label || `Camera ${index + 1}`;
      cameraPickerSelect.append(option);
    });

    cameraPicker.hidden = cameras.length < 2;
    cameraPickerSelect.value = cameras.some((camera) => camera.deviceId === currentDeviceId)
      ? currentDeviceId
      : "";
  }

  function showError(message) {
    errorMessage.textContent = message;
  }

  function stabilizeNavarasa(data) {
    if (data.label === "No face detected") {
      navarasaCandidate = null;
      navarasaCandidateFrames = 0;
      stableNavarasa = { label: data.label, confidence: data.confidence };
      return data;
    }

    if (data.label === stableNavarasa?.label) {
      navarasaCandidate = null;
      navarasaCandidateFrames = 0;
      stableNavarasa = { label: data.label, confidence: data.confidence };
      return data;
    }

    if (data.label === navarasaCandidate) {
      navarasaCandidateFrames += 1;
    } else {
      navarasaCandidate = data.label;
      navarasaCandidateFrames = 1;
    }

    if (navarasaCandidateFrames >= NAVARASA_STABLE_FRAMES) {
      stableNavarasa = { label: data.label, confidence: data.confidence };
      navarasaCandidate = null;
      navarasaCandidateFrames = 0;
      return data;
    }

    return stableNavarasa
      ? { ...data, ...stableNavarasa }
      : { ...data, label: "Stabilizing facial cues", confidence: 0 };
  }

  function renderResults(data) {
    if (data.module !== moduleName) {
      throw new Error("The server returned a result for a different practice module.");
    }

    if (moduleName === "hasta") {
      modulePage.querySelector(".result-label").textContent = data.label;
      modulePage.querySelector(".result-confidence").textContent =
        data.confidence > 0
          ? `${(data.confidence * 100).toFixed(1)}% model confidence`
          : "No confident hand prediction available.";
      modulePage.querySelector(".hands-detected").textContent = data.hands_detected;
      const targetMatch = modulePage.querySelector(".target-match");
      targetMatch.classList.toggle("hidden", data.target_matches === null);
      if (data.target_matches !== null) {
        targetMatch.querySelector("strong").textContent = data.target_matches
          ? `${data.target_mudra} · match`
          : `${data.target_mudra} · keep practising`;
      }
    } else if (moduleName === "navarasa") {
      data = stabilizeNavarasa(data);
      modulePage.querySelector(".result-label").textContent = data.label;
      modulePage.querySelector(".result-confidence").textContent =
        data.label === "No face detected"
          ? "No face detected in this frame."
          : data.label === "Neutral facial cues"
            ? "No strong non-neutral facial-action cue."
            : data.label === "Uncertain facial cues"
              ? "Facial-action cues are weak or overlap."
              : data.label === "Stabilizing facial cues"
                ? "Waiting for a consistent cue across frames."
                : `${data.confidence.toFixed(2)} heuristic cue strength · not a probability`;
      const list = modulePage.querySelector(".blendshape-list");
      list.replaceChildren();
      if (data.blendshapes.length) {
        for (const cue of data.blendshapes) {
          const item = document.createElement("li");
          item.textContent = `${cue.name}: ${(cue.score * 100).toFixed(1)}%`;
          list.append(item);
        }
      } else {
        const item = document.createElement("li");
        item.textContent = "No face blendshape data detected.";
        list.append(item);
      }
    } else {
      modulePage.querySelector(".posture-label").textContent = data.posture.message;
      modulePage.querySelector(".aramandi-label").textContent = data.aramandi.message;
      const angles = data.aramandi.knee_angles;
      modulePage.querySelector(".module-knee-angles").textContent = angles
        ? `Estimated knee angles: ${angles[0]}° / ${angles[1]}°`
        : "Knee angles unavailable until both legs are visible.";
    }

    const requestId = ++overlayRequestId;
    const image = new Image();
    image.src = `data:image/png;base64,${data.overlay}`;
    image.onload = () => {
      if (!active || requestId !== overlayRequestId) return;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
    };
  }

  async function analyzeFrame() {
    if (!active || requestPending || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      if (active) frameTimer = window.setTimeout(analyzeFrame, 250);
      return;
    }

    requestPending = true;
    const requestCameraId = cameraRequestId;
    try {
      captureCanvas.width = 640;
      captureCanvas.height = Math.round(640 * video.videoHeight / video.videoWidth) || 480;
      captureContext.setTransform(-1, 0, 0, 1, captureCanvas.width, 0);
      captureContext.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      const frame = await new Promise((resolve) =>
        captureCanvas.toBlob(resolve, "image/jpeg", 0.7),
      );
      if (!frame) throw new Error("Could not capture a camera frame.");

      const form = new FormData();
      form.append("frame", frame, "frame.jpg");
      if (targetSelect) form.append("target_mudra", targetSelect.value);
      const csrfToken = document.querySelector('meta[name="csrf-token"]').content;
      const response = await fetch(endpoint, {
        method: "POST",
        headers: { "X-CSRFToken": csrfToken },
        body: form,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not analyze the camera frame.");
      if (!active || requestCameraId !== cameraRequestId) return;
      renderResults(data);
      status.textContent = "Live analysis active";
      errorMessage.textContent = "";
    } catch (error) {
      showError(error.message);
      status.textContent = "Analysis paused";
    } finally {
      requestPending = false;
      if (active) frameTimer = window.setTimeout(analyzeFrame, FRAME_INTERVAL_MS);
    }
  }

  async function startCamera() {
    if (active || startButton.disabled) return;
    showError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      showError("Camera access requires localhost or a secure HTTPS connection.");
      return;
    }
    const requestId = ++cameraRequestId;
    startButton.disabled = true;
    let requestedStream = null;
    try {
      const videoConstraints = {
        width: { ideal: 640 },
        height: { ideal: 480 },
      };
      if (cameraPickerSelect.value) {
        videoConstraints.deviceId = { exact: cameraPickerSelect.value };
      }
      requestedStream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
      if (requestId !== cameraRequestId) {
        releaseStream(requestedStream);
        return;
      }
      stream = requestedStream;
      video.srcObject = stream;
      await video.play();
      if (requestId !== cameraRequestId) {
        releaseStream(requestedStream);
        return;
      }
      active = true;
      placeholder.classList.add("hidden");
      startButton.textContent = "Camera Running";
      stopButton.disabled = false;
      status.textContent = "Camera on";
      try {
        await updateCameraOptions();
      } catch {
        showError("Camera is active, but the available camera list could not be loaded.");
      }
      frameTimer = window.setTimeout(analyzeFrame, 100);
    } catch (error) {
      releaseStream(requestedStream);
      if (requestId !== cameraRequestId) return;
      stream = null;
      video.srcObject = null;
      showError(cameraErrorMessage(error));
      status.textContent = "Camera unavailable";
    } finally {
      if (requestId === cameraRequestId) startButton.disabled = false;
    }
  }

  async function changeCamera() {
    if (!active || !navigator.mediaDevices?.getUserMedia) return;

    const requestId = ++cameraRequestId;
    const previousStream = stream;
    const selectedDeviceId = cameraPickerSelect.value;
    const currentDeviceId = previousStream?.getVideoTracks()[0]?.getSettings().deviceId;
    if (selectedDeviceId === currentDeviceId) return;

    cameraPickerSelect.disabled = true;
    showError("");
    let requestedStream = null;
    try {
      const videoConstraints = {
        width: { ideal: 640 },
        height: { ideal: 480 },
      };
      if (selectedDeviceId) videoConstraints.deviceId = { exact: selectedDeviceId };
      requestedStream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
      if (requestId !== cameraRequestId || !active) {
        releaseStream(requestedStream);
        return;
      }

      video.srcObject = requestedStream;
      await video.play();
      if (requestId !== cameraRequestId || !active) {
        releaseStream(requestedStream);
        return;
      }

      stream = requestedStream;
      releaseStream(previousStream);
      overlayRequestId += 1;
      context.clearRect(0, 0, canvas.width, canvas.height);
      status.textContent = "Camera on";
      try {
        await updateCameraOptions();
      } catch {
        showError("Camera is active, but the available camera list could not be loaded.");
      }
    } catch (error) {
      releaseStream(requestedStream);
      if (requestId !== cameraRequestId || !active) return;
      if (video.srcObject !== previousStream) {
        video.srcObject = previousStream;
        try {
          await video.play();
        } catch (resumeError) {
          stopCamera();
          status.textContent = "Camera unavailable";
          showError(
            `Could not switch cameras: ${error.message}. The previous camera could not resume: ${resumeError.message}`,
          );
          return;
        }
      }
      cameraPickerSelect.value = currentDeviceId || "";
      showError(cameraErrorMessage(error));
    } finally {
      if (requestId === cameraRequestId) cameraPickerSelect.disabled = false;
    }
  }

  function stopCamera() {
    cameraRequestId += 1;
    active = false;
    overlayRequestId += 1;
    window.clearTimeout(frameTimer);
    releaseStream(stream);
    stream = null;
    video.pause();
    video.srcObject = null;
    context.clearRect(0, 0, canvas.width, canvas.height);
    canvas.width = 640;
    canvas.height = 480;
    placeholder.classList.remove("hidden");
    startButton.textContent = "Start Camera";
    startButton.disabled = false;
    stopButton.disabled = true;
    cameraPickerSelect.disabled = false;
    status.textContent = "Camera off";
    navarasaCandidate = null;
    navarasaCandidateFrames = 0;
    stableNavarasa = null;
  }

  startButton.addEventListener("click", startCamera);
  stopButton.addEventListener("click", stopCamera);
  cameraPickerSelect.addEventListener("change", changeCamera);
  window.addEventListener("pagehide", stopCamera);

  if (targetSelect) {
    fetch("/api/classes")
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Could not load Hasta classes.");
        for (const group of data.groups) {
          if (!group.classes.length) continue;
          const optionGroup = document.createElement("optgroup");
          optionGroup.label = group.name;
          for (const className of group.classes) {
            const option = document.createElement("option");
            option.value = className;
            option.textContent = className;
            optionGroup.append(option);
          }
          targetSelect.append(optionGroup);
        }
        const requestedTarget = new URLSearchParams(window.location.search).get("target");
        if (requestedTarget) {
          const knownTarget = [...targetSelect.options].find(
            (option) => option.value.toLowerCase() === requestedTarget.toLowerCase(),
          );
          if (knownTarget) targetSelect.value = knownTarget.value;
        }
      })
      .catch((error) => showError(error.message));
  }
}
