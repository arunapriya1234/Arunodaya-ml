import base64
import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from adapters.hand_detector import HandDetector
from adapters.pose_face_detector import PoseFaceDetector
from services.dance_feedback import AramandiTimer, analyze_pose, identify_navarasa
from services.pitch_tracker import nearest_swara
from services.predictor import GesturePredictor
from services.smoothing import PredictionSmoother

logger = logging.getLogger(__name__)


@dataclass
class PracticeState:
    smoother: PredictionSmoother = field(
        default_factory=lambda: PredictionSmoother(buffer_size=5, cooldown_seconds=0.2)
    )
    aramandi_timer: AramandiTimer = field(default_factory=AramandiTimer)
    last_timestamp: float | None = None


@dataclass
class VideoSummary:
    frames: int = 0
    mudras: Counter = field(default_factory=Counter)
    rasas: Counter = field(default_factory=Counter)
    posture_passes: int = 0
    aramandi_passes: int = 0
    aramandi_seconds: float = 0.0
    mudra_matches: int = 0
    mudra_target_samples: int = 0
    confidence_total: float = 0.0


class PracticeAnalyzer:
    """Shared model runner used by live webcam frames and uploaded videos."""

    def __init__(self, model_dir: str = "outputs/models/landmark_mlp"):
        self.hasta_error = None
        try:
            self.predictor = GesturePredictor(model_dir=model_dir, confidence_threshold=0.50)
        except (FileNotFoundError, ValueError) as exc:
            self.predictor = None
            self.hasta_error = str(exc)
            logger.warning("Hasta Mudra model unavailable: %s", exc)
        self.hand_detector = HandDetector(max_num_hands=2)
        self.pose_face_detector = PoseFaceDetector()
        self.lock = threading.Lock()

    @property
    def hasta_available(self) -> bool:
        return self.predictor is not None

    @property
    def mudra_classes(self):
        return self.predictor.classes if self.predictor is not None else []

    @staticmethod
    def _encode_landmark_overlay(frame: np.ndarray, annotated: np.ndarray) -> str:
        overlay = cv2.cvtColor(annotated, cv2.COLOR_BGR2BGRA)
        overlay[:, :, 3] = np.any(annotated != frame, axis=2).astype(np.uint8) * 255
        encoded, png = cv2.imencode(".png", overlay)
        if not encoded:
            raise RuntimeError("Could not encode the camera landmark overlay")
        return base64.b64encode(png.tobytes()).decode("ascii")

    def _analyze_frame(
        self,
        frame: np.ndarray,
        target_mudra: str | None,
        state: PracticeState,
        timestamp: float,
        sa_frequency: float | None = None,
        pitch_frequency: float | None = None,
    ):
        if self.predictor is not None:
            hand_coords, annotated = self.hand_detector.find_landmarks(frame, draw=False)
            raw_label, confidence, top3 = self.predictor.predict(
                hand_coords,
                image_shape=frame.shape[:2],
            )
            stable_label = state.smoother.update(raw_label, timestamp)
        else:
            hand_coords = None
            annotated = frame.copy()
            raw_label = "UNAVAILABLE"
            confidence = 0.0
            top3 = []
            stable_label = "UNAVAILABLE"

        pose_landmarks, blendshapes, annotated = self.pose_face_detector.analyze(annotated)
        pose_feedback = analyze_pose(pose_landmarks)
        delta = 0.0
        if state.last_timestamp is not None:
            delta = min(max(timestamp - state.last_timestamp, 0.0), 1.0)
        state.last_timestamp = timestamp
        aramandi_seconds = state.aramandi_timer.update(pose_feedback.aramandi_ok, delta)
        rasa_label, rasa_confidence = identify_navarasa(blendshapes)

        if self.predictor is None:
            mudra_matches = None
            mudra_status = "UNAVAILABLE"
            mudra_color = (0, 190, 255)
        elif target_mudra and stable_label not in ("NO HAND DETECTED", "UNCERTAIN"):
            mudra_matches = stable_label == target_mudra
            mudra_status = "CORRECT" if mudra_matches else "INCORRECT"
            mudra_color = (0, 200, 0) if mudra_matches else (0, 0, 255)
        else:
            mudra_matches = None
            mudra_status = stable_label if stable_label != "NO HAND DETECTED" else "NO HAND"
            mudra_color = (0, 190, 255)

        if hand_coords is not None:
            self.hand_detector.draw_landmarks(annotated, hand_coords, mudra_color)

        pitch_result = None
        if pitch_frequency and sa_frequency:
            swara, cents = nearest_swara(pitch_frequency, sa_frequency)
            pitch_result = {
                "swara": swara,
                "cents": round(cents, 1),
                "in_tune": abs(cents) <= 35,
                "frequency": round(pitch_frequency, 1),
            }

        result = {
            "mudra": stable_label,
            "confidence": round(float(confidence), 4),
            "mudra_status": mudra_status,
            "mudra_matches": mudra_matches,
            "mudra_error": self.hasta_error,
            "target_mudra": target_mudra,
            "top_predictions": [
                {"name": name, "confidence": round(float(score), 4)}
                for name, score in top3
            ],
            "posture": {
                "ok": pose_feedback.posture_ok,
                "message": pose_feedback.posture_message,
            },
            "aramandi": {
                "ok": pose_feedback.aramandi_ok,
                "message": pose_feedback.aramandi_message,
                "seconds": round(aramandi_seconds, 1),
                "knee_angles": (
                    [round(angle, 1) for angle in pose_feedback.knee_angles]
                    if pose_feedback.knee_angles
                    else None
                ),
            },
            "expression": {
                "label": rasa_label,
                "confidence": round(float(rasa_confidence), 4),
            },
            "pitch": pitch_result,
        }
        return result, annotated

    def analyze_module_frame(
        self,
        frame: np.ndarray,
        module: str,
        target_mudra: str | None = None,
    ):
        """Analyze a frame for exactly one requested practice module."""
        if module not in {"hasta", "navarasa", "posture"}:
            raise ValueError(f"Unknown practice module: {module}")

        with self.lock:
            annotated = frame.copy()
            if module == "hasta":
                if self.predictor is None:
                    return {
                        "module": module,
                        "available": False,
                        "error": self.hasta_error,
                        "label": "UNAVAILABLE",
                        "confidence": 0.0,
                        "target_mudra": target_mudra,
                        "target_matches": None,
                        "top_predictions": [],
                        "hands_detected": 0,
                    }
                hand_coords, annotated = self.hand_detector.find_landmarks(frame)
                label, confidence, top3 = self.predictor.predict(
                    hand_coords,
                    image_shape=frame.shape[:2],
                )
                result = {
                    "module": module,
                    "label": label,
                    "confidence": round(float(confidence), 4),
                    "target_mudra": target_mudra,
                    "target_matches": (
                        label == target_mudra
                        if target_mudra and label not in ("NO HAND DETECTED", "UNCERTAIN")
                        else None
                    ),
                    "top_predictions": [
                        {"name": name, "confidence": round(float(score), 4)}
                        for name, score in top3
                    ],
                    "hands_detected": len(hand_coords or []),
                }
            elif module == "navarasa":
                blendshapes, annotated = self.pose_face_detector.analyze_face(frame)
                label, confidence = identify_navarasa(blendshapes)
                result = {
                    "module": module,
                    "label": label,
                    "confidence": round(float(confidence), 4),
                    "blendshapes": [
                        {"name": item.category_name, "score": round(float(item.score), 4)}
                        for item in sorted(
                            blendshapes, key=lambda item: item.score, reverse=True
                        )[:5]
                    ],
                }
            else:
                pose_landmarks, annotated = self.pose_face_detector.analyze_pose(frame)
                feedback = analyze_pose(pose_landmarks)
                result = {
                    "module": module,
                    "posture": {
                        "ok": feedback.posture_ok,
                        "message": feedback.posture_message,
                    },
                    "aramandi": {
                        "ok": feedback.aramandi_ok,
                        "message": feedback.aramandi_message,
                        "knee_angles": (
                            [round(angle, 1) for angle in feedback.knee_angles]
                            if feedback.knee_angles
                            else None
                        ),
                    },
                }

        encoded, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not encoded:
            raise RuntimeError("Could not encode the analyzed camera frame")
        result["image"] = base64.b64encode(jpeg.tobytes()).decode("ascii")
        result["overlay"] = self._encode_landmark_overlay(frame, annotated)
        return result

    def analyze_live_frame(
        self,
        frame: np.ndarray,
        target_mudra: str | None,
        state: PracticeState,
        timestamp: float,
        sa_frequency: float | None = None,
        pitch_frequency: float | None = None,
    ):
        with self.lock:
            result, annotated = self._analyze_frame(
                frame,
                target_mudra,
                state,
                timestamp,
                sa_frequency,
                pitch_frequency,
            )
        encoded, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not encoded:
            raise RuntimeError("Could not encode the analyzed camera frame")
        result["image"] = base64.b64encode(jpeg.tobytes()).decode("ascii")
        return result

    def analyze_video(self, video_path: str, target_mudra: str | None):
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            capture.release()
            raise ValueError("Could not read the uploaded video file")

        state = PracticeState()
        summary = VideoSummary()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        sample_interval = 0.2
        next_sample = 0.0
        frame_index = 0
        try:
            while True:
                has_frame, frame = capture.read()
                if not has_frame:
                    break

                media_timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not np.isfinite(media_timestamp) or media_timestamp <= 0:
                    media_timestamp = frame_index / fps
                frame_index += 1
                if media_timestamp + 1e-6 < next_sample:
                    continue
                next_sample = media_timestamp + sample_interval

                with self.lock:
                    result, _ = self._analyze_frame(
                        frame,
                        target_mudra,
                        state,
                        media_timestamp,
                    )
                summary.frames += 1
                summary.mudras[result["mudra"]] += 1
                if result["expression"]["label"] != "No face detected":
                    summary.rasas[result["expression"]["label"]] += 1
                summary.posture_passes += int(result["posture"]["ok"])
                summary.aramandi_passes += int(result["aramandi"]["ok"])
                summary.aramandi_seconds = result["aramandi"]["seconds"]
                summary.confidence_total += result["confidence"]
                if target_mudra and result["mudra_matches"] is not None:
                    summary.mudra_target_samples += 1
                    summary.mudra_matches += int(result["mudra_matches"])
        finally:
            capture.release()

        if summary.frames == 0:
            raise ValueError("The uploaded video contains no readable frames")

        return {
            "sampled_frames": summary.frames,
            "duration_seconds": round(max(0.0, frame_index / fps)),
            "mudras": summary.mudras.most_common(10),
            "navarasa": summary.rasas.most_common(9),
            "posture_pass_percent": round(100 * summary.posture_passes / summary.frames),
            "aramandi_pass_percent": round(100 * summary.aramandi_passes / summary.frames),
            "aramandi_seconds": round(summary.aramandi_seconds, 1),
            "mudra_target": target_mudra,
            "mudra_match_percent": (
                round(100 * summary.mudra_matches / summary.mudra_target_samples)
                if summary.mudra_target_samples
                else None
            ),
            "average_mudra_confidence": round(
                summary.confidence_total / summary.frames, 4
            ),
            "note": (
                "Video sampled at up to 5 frames/second; Swara pitch guidance uses "
                "the live microphone and is not analyzed from the video's audio."
            ),
        }

    def close(self):
        self.hand_detector.close()
        self.pose_face_detector.close()


class PracticeStateStore:
    def __init__(self, max_sessions: int = 128):
        self.max_sessions = max_sessions
        self.states: dict[str, tuple[float, PracticeState]] = {}
        self.lock = threading.Lock()

    def get(self, session_id: str) -> PracticeState:
        now = time.monotonic()
        with self.lock:
            expired = [
                key for key, (last_seen, _) in self.states.items()
                if now - last_seen > 3600
            ]
            for key in expired:
                del self.states[key]
            if session_id in self.states:
                _, state = self.states[session_id]
                self.states[session_id] = (now, state)
                return state
            if len(self.states) >= self.max_sessions:
                oldest = min(self.states, key=lambda key: self.states[key][0])
                del self.states[oldest]
            state = PracticeState()
            self.states[session_id] = (now, state)
            return state

    def reset(self, session_id: str):
        with self.lock:
            self.states.pop(session_id, None)
