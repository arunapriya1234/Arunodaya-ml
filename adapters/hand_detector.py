
import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class HandDetector:
    """Detect up to two hands using MediaPipe HandLandmarker."""

    def __init__(
        self,
        model_path="hand_landmarker.task",
        max_num_hands=2,
        static_image_mode=False,
        min_hand_detection_confidence=0.2,
        min_hand_presence_confidence=0.2,
        min_tracking_confidence=0.2,
        **kwargs,
    ):
        self.model_path = model_path
        self.max_num_hands = max(1, min(int(max_num_hands), 2))
        self.static_image_mode = static_image_mode
        self.min_hand_detection_confidence = float(min_hand_detection_confidence)
        self.min_hand_presence_confidence = float(min_hand_presence_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.detector = None

        if not os.path.exists(self.model_path):
            print("Downloading MediaPipe hand model...")
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/1/"
                "hand_landmarker.task"
            )
            urllib.request.urlretrieve(url, self.model_path)
            print("Download completed.")

        base_options = python.BaseOptions(
            model_asset_path=self.model_path
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

    def find_landmarks(self, frame_bgr, draw=True):
        """Return detected hand coordinates and an annotated frame."""

        if frame_bgr is None or frame_bgr.size == 0:
            return None, frame_bgr

        annotated_frame = frame_bgr.copy()

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        result = self.detector.detect(mp_image)
        all_coords = []

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                coords = np.array(
                    [
                        [point.x, point.y, point.z]
                        for point in hand_landmarks
                    ],
                    dtype=np.float32,
                )
                all_coords.append(coords)

        if draw and all_coords:
            self.draw_landmarks(
                annotated_frame,
                all_coords,
                (0, 255, 0),
            )

        return (all_coords if all_coords else None), annotated_frame

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    @staticmethod
    def draw_landmarks(frame, all_coords, color=(0, 255, 0)):
        """Draw the skeleton of every detected hand."""

        if not all_coords:
            return

        height, width = frame.shape[:2]

        for coords in all_coords:
            points = [
                (
                    int(np.clip(p[0] * width, 0, width - 1)),
                    int(np.clip(p[1] * height, 0, height - 1)),
                )
                for p in coords
            ]

            for first, second in HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    points[first],
                    points[second],
                    color,
                    2,
                )

            for point in points:
                cv2.circle(frame, point, 4, color, -1)
