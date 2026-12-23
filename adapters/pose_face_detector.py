import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


POSE_CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 31), (28, 32),
)
FACE_POINTS = (10, 33, 133, 159, 145, 263, 362, 386, 374, 61, 291, 13, 14)


class PoseFaceDetector:
    """MediaPipe Tasks adapter for body pose and facial blendshape landmarks."""

    POSE_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )
    FACE_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    )

    def __init__(
        self,
        model_dir: str = "outputs/mediapipe",
        enable_pose: bool = True,
        enable_face: bool = True,
    ):
        if not enable_pose and not enable_face:
            raise ValueError("Enable at least one MediaPipe task.")
        os.makedirs(model_dir, exist_ok=True)
        self.pose_detector = None
        self.face_detector = None
        self._last_pose_timestamp_ms = 0
        self._last_face_timestamp_ms = 0

        if enable_pose:
            pose_path = self._ensure_model(
                os.path.join(model_dir, "pose_landmarker_lite.task"),
                self.POSE_MODEL_URL,
            )
            self.pose_detector = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=pose_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
        if enable_face:
            face_path = self._ensure_model(
                os.path.join(model_dir, "face_landmarker.task"),
                self.FACE_MODEL_URL,
            )
            self.face_detector = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=face_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                    output_face_blendshapes=True,
                )
            )

    @staticmethod
    def _ensure_model(path: str, url: str) -> str:
        if not os.path.exists(path):
            print(f"Downloading MediaPipe model: {os.path.basename(path)}")
            download_path = f"{path}.download"
            try:
                urllib.request.urlretrieve(url, download_path)
                os.replace(download_path, path)
            except OSError as error:
                raise RuntimeError(f"Could not download MediaPipe model from {url}") from error
        return path

    def analyze(self, frame_bgr: np.ndarray):
        pose_landmarks, annotated_frame = self.analyze_pose(frame_bgr)
        blendshapes, annotated_frame = self.analyze_face(annotated_frame)
        return pose_landmarks, blendshapes, annotated_frame

    def analyze_pose(self, frame_bgr: np.ndarray):
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        pose_landmarks = None
        if self.pose_detector is not None:
            timestamp_ms = max(
                time.monotonic_ns() // 1_000_000,
                self._last_pose_timestamp_ms + 1,
            )
            self._last_pose_timestamp_ms = timestamp_ms
            pose_result = self.pose_detector.detect_for_video(mp_image, timestamp_ms)
            pose_landmarks = (
                pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None
            )

        annotated_frame = frame_bgr.copy()
        height, width = frame_bgr.shape[:2]

        if pose_landmarks:
            for first, second in POSE_CONNECTIONS:
                point_a = pose_landmarks[first]
                point_b = pose_landmarks[second]
                if min(point_a.visibility, point_b.visibility) >= 0.4:
                    start = (int(point_a.x * width), int(point_a.y * height))
                    end = (int(point_b.x * width), int(point_b.y * height))
                    cv2.line(annotated_frame, start, end, (255, 180, 0), 2)

            for landmark in pose_landmarks:
                if landmark.visibility >= 0.4:
                    point = (int(landmark.x * width), int(landmark.y * height))
                    cv2.circle(annotated_frame, point, 4, (255, 180, 0), -1)

        return pose_landmarks, annotated_frame

    def analyze_face(self, frame_bgr: np.ndarray):
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        blendshapes = []
        face_landmarks = []
        if self.face_detector is not None:
            timestamp_ms = max(
                time.monotonic_ns() // 1_000_000,
                self._last_face_timestamp_ms + 1,
            )
            self._last_face_timestamp_ms = timestamp_ms
            face_result = self.face_detector.detect_for_video(mp_image, timestamp_ms)
            blendshapes = (
                face_result.face_blendshapes[0] if face_result.face_blendshapes else []
            )
            face_landmarks = face_result.face_landmarks

        annotated_frame = frame_bgr.copy()
        height, width = frame_bgr.shape[:2]
        if face_landmarks:
            for detected_face in face_landmarks:
                for index in FACE_POINTS:
                    landmark = detected_face[index]
                    point = (int(landmark.x * width), int(landmark.y * height))
                    cv2.circle(annotated_frame, point, 2, (255, 200, 0), -1)

        return blendshapes, annotated_frame

    def close(self):
        if self.pose_detector is not None:
            self.pose_detector.close()
        if self.face_detector is not None:
            self.face_detector.close()
