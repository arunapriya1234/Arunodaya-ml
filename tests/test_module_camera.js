const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(
  path.join(__dirname, "..", "static", "module.js"),
  "utf8",
);

function createHarness(moduleName, responseOverrides = {}) {
  const timers = [];
  const pageListeners = new Map();
  const cameraRequests = [];
  const streams = [];
  const frameUploads = [];
  const canvasOperations = [];

  class Element {
    constructor(tagName = "") {
      this.tagName = tagName;
      this.dataset = {};
      this.listeners = {};
      this.children = [];
      this.options = this.children;
      this.hidden = false;
      this.disabled = false;
      this.value = "";
      this.textContent = "";
      this.classList = {
        add() {},
        remove() {},
        toggle() {},
      };
    }

    addEventListener(name, callback) {
      this.listeners[name] = callback;
    }

    setAttribute() {}

    append(...items) {
      this.children.push(...items);
      this.options = this.children;
    }

    replaceChildren(...items) {
      this.children = [...items];
      this.options = this.children;
    }

    before(element) {
      this.beforeElement = element;
    }

    getContext() {
      return {
        clearRect() {},
        drawImage() {},
        setTransform() {},
      };
    }

    toBlob(callback, type, quality) {
      this.blobSettings = { type, quality };
      callback(new Blob(["frame"], { type }));
    }

    pause() {}
  }

  const selectors = [
    ".module-video",
    ".module-canvas",
    ".module-placeholder",
    ".camera-status",
    ".module-error",
    ".start-camera",
    ".stop-camera",
    ".module-controls",
    ".result-label",
    ".result-confidence",
    ".hands-detected",
    ".target-match",
    ".blendshape-list",
    ".posture-label",
    ".aramandi-label",
    ".module-knee-angles",
  ];
  const elements = new Map(selectors.map((selector) => [selector, new Element()]));
  const video = elements.get(".module-video");
  video.readyState = 2;
  video.videoWidth = 640;
  video.videoHeight = 480;
  video.play = async () => {};
  const outputCanvas = elements.get(".module-canvas");
  outputCanvas.getContext = () => ({
    clearRect(...args) {
      canvasOperations.push({ operation: "clear", args });
    },
    drawImage(image) {
      canvasOperations.push({ operation: "draw", source: image.source });
    },
  });

  const modulePage = new Element();
  modulePage.dataset.module = moduleName;
  modulePage.dataset.endpoint = `/api/modules/${moduleName}/frame`;
  modulePage.querySelector = (selector) => elements.get(selector) || null;

  const mediaDevices = {
    async getUserMedia(constraints) {
      cameraRequests.push(constraints);
      const deviceId = constraints.video.deviceId?.exact || "integrated-webcam";
      const track = {
        stopped: false,
        stop() {
          this.stopped = true;
        },
        getSettings() {
          return { deviceId };
        },
      };
      const stream = {
        track,
        getTracks() {
          return [track];
        },
        getVideoTracks() {
          return [track];
        },
      };
      streams.push(stream);
      return stream;
    },
    async enumerateDevices() {
      return [
        { kind: "videoinput", deviceId: "integrated-webcam", label: "Built-in webcam" },
        { kind: "videoinput", deviceId: "usb-webcam", label: "USB webcam" },
      ];
    },
  };

  class TestFormData {
    constructor() {
      this.values = [];
    }

    append(...values) {
      this.values.push(values);
    }
  }

  class TestImage {
    constructor() {
      this.naturalWidth = 640;
      this.naturalHeight = 480;
    }

    set src(value) {
      this.source = value;
      queueMicrotask(() => this.onload?.());
    }
  }

  const context = {
    Blob,
    FormData: TestFormData,
    HTMLMediaElement: { HAVE_CURRENT_DATA: 2 },
    Image: TestImage,
    URLSearchParams,
    document: {
      querySelector(selector) {
        if (selector === ".module-page") return modulePage;
        if (selector === 'meta[name="csrf-token"]') return { content: "test-token" };
        return null;
      },
      createElement(tagName) {
        return new Element(tagName);
      },
    },
    fetch: async (endpoint, options) => {
      frameUploads.push({ endpoint, options });
      return {
        ok: true,
        async json() {
          return {
            module: moduleName,
            label: "Sringara",
            confidence: 0.7,
            blendshapes: [],
            hands_detected: 1,
            target_matches: null,
            posture: { message: "Alignment looks steady" },
            aramandi: { message: "Aramandi held", knee_angles: null },
            image: "encoded-frame",
            overlay: "encoded-overlay",
            ...responseOverrides,
          };
        },
      };
    },
    navigator: { mediaDevices },
    window: {
      setTimeout(callback, delay) {
        const timer = { callback, delay, cancelled: false };
        timers.push(timer);
        return timer;
      },
      clearTimeout(timer) {
        if (timer) timer.cancelled = true;
      },
      addEventListener(name, callback) {
        pageListeners.set(name, callback);
      },
    },
  };
  vm.runInNewContext(source, context, { filename: "static/module.js" });

  return {
    elements,
    timers,
    pageListeners,
    cameraRequests,
    streams,
    frameUploads,
    canvasOperations,
  };
}

for (const moduleName of ["hasta", "navarasa", "posture"]) {
  test(`${moduleName} uses a smooth default camera preview and releases its stream`, async () => {
    const harness = createHarness(moduleName);
    const { elements, timers, cameraRequests, streams, frameUploads, canvasOperations } = harness;

    await elements.get(".start-camera").listeners.click();
    assert.equal(cameraRequests[0].video.deviceId, undefined);
    assert.equal(cameraRequests[0].video.facingMode, undefined);
    assert.equal(cameraRequests[0].video.width.ideal, 640);
    assert.equal(cameraRequests[0].video.height.ideal, 480);
    assert.equal(elements.get(".module-video").srcObject, streams[0]);
    assert.equal(timers[0].delay, 100);

    const cameraPicker = elements.get(".module-controls").beforeElement.children[1];
    assert.equal(cameraPicker.hidden, false);
    assert.equal(cameraPicker.value, "integrated-webcam");
    cameraPicker.value = "usb-webcam";
    await cameraPicker.listeners.change();
    assert.equal(cameraRequests[1].video.deviceId.exact, "usb-webcam");
    assert.equal(streams[0].track.stopped, true);

    const frameTimer = timers.find((timer) => timer.delay === 100 && !timer.cancelled);
    await frameTimer.callback();
    assert.equal(frameUploads[0].endpoint, `/api/modules/${moduleName}/frame`);
    assert.equal(frameUploads[0].options.body.values[0][1].type, "image/jpeg");
    assert.equal(frameUploads[0].options.body.values[0][1].size > 0, true);
    assert.equal(elements.get(".module-canvas").width, 640);
    assert.ok(canvasOperations.some((operation) => operation.operation === "clear"));
    assert.ok(
      canvasOperations.some(
        (operation) =>
          operation.operation === "draw" &&
          operation.source === "data:image/png;base64,encoded-overlay",
      ),
    );
    assert.equal(timers.at(-1).delay, 100);

    await elements.get(".stop-camera").listeners.click();
    assert.equal(streams[1].track.stopped, true);
    assert.equal(elements.get(".module-video").srcObject, null);
    assert.equal(canvasOperations.at(-1).operation, "clear");
  });
}

test("Navarasa waits for a consistent cue and labels its score as heuristic", async () => {
  const harness = createHarness("navarasa");
  const { elements, timers } = harness;
  await elements.get(".start-camera").listeners.click();

  for (let frame = 0; frame < 3; frame += 1) {
    const timer = timers.filter((item) => item.delay === 100 && !item.cancelled).at(-1);
    await timer.callback();
    if (frame === 0) {
      assert.equal(elements.get(".result-label").textContent, "Stabilizing facial cues");
    }
  }

  assert.equal(elements.get(".result-label").textContent, "Sringara");
  assert.match(elements.get(".result-confidence").textContent, /heuristic cue strength/);
  assert.doesNotMatch(elements.get(".result-confidence").textContent, /%/);
});

test("Leaving a module releases the active webcam track", async () => {
  const harness = createHarness("posture");
  await harness.elements.get(".start-camera").listeners.click();

  harness.pageListeners.get("pagehide")();

  assert.equal(harness.streams[0].track.stopped, true);
  assert.equal(harness.elements.get(".module-video").srcObject, null);
});
