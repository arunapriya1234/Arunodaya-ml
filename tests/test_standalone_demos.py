import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from adapters.pose_face_detector import PoseFaceDetector, vision


class IndependentDetectorTests(unittest.TestCase):
    def test_default_mode_initializes_and_closes_both_detectors(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with (
                patch.object(
                    PoseFaceDetector,
                    "_ensure_model",
                    side_effect=lambda path, _url: path,
                ),
                patch.object(
                    vision.PoseLandmarker, "create_from_options"
                ) as create_pose,
                patch.object(
                    vision.FaceLandmarker, "create_from_options"
                ) as create_face,
            ):
                detector = PoseFaceDetector(model_dir=model_dir)

                create_pose.assert_called_once()
                create_face.assert_called_once()
                self.assertEqual(
                    create_pose.call_args.args[0].running_mode,
                    vision.RunningMode.VIDEO,
                )
                self.assertEqual(
                    create_face.call_args.args[0].running_mode,
                    vision.RunningMode.VIDEO,
                )
                detector.close()
                create_pose.return_value.close.assert_called_once()
                create_face.return_value.close.assert_called_once()

    def test_face_only_mode_initializes_and_closes_only_face_detector(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with (
                patch.object(
                    PoseFaceDetector,
                    "_ensure_model",
                    side_effect=lambda path, _url: path,
                ),
                patch.object(
                    vision.PoseLandmarker, "create_from_options"
                ) as create_pose,
                patch.object(
                    vision.FaceLandmarker, "create_from_options"
                ) as create_face,
            ):
                detector = PoseFaceDetector(
                    model_dir=model_dir,
                    enable_pose=False,
                    enable_face=True,
                )

                self.assertIsNone(detector.pose_detector)
                create_pose.assert_not_called()
                create_face.assert_called_once()
                self.assertEqual(
                    create_face.call_args.args[0].running_mode,
                    vision.RunningMode.VIDEO,
                )
                detector.close()
                create_face.return_value.close.assert_called_once()

    def test_pose_only_mode_initializes_and_closes_only_pose_detector(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with (
                patch.object(
                    PoseFaceDetector,
                    "_ensure_model",
                    side_effect=lambda path, _url: path,
                ),
                patch.object(
                    vision.PoseLandmarker, "create_from_options"
                ) as create_pose,
                patch.object(
                    vision.FaceLandmarker, "create_from_options"
                ) as create_face,
            ):
                detector = PoseFaceDetector(
                    model_dir=model_dir,
                    enable_pose=True,
                    enable_face=False,
                )

                self.assertIsNone(detector.face_detector)
                create_pose.assert_called_once()
                create_face.assert_not_called()
                detector.close()
                create_pose.return_value.close.assert_called_once()

    def test_video_mode_receives_increasing_timestamps_for_live_frames(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with (
                patch.object(
                    PoseFaceDetector,
                    "_ensure_model",
                    side_effect=lambda path, _url: path,
                ),
                patch.object(
                    vision.PoseLandmarker, "create_from_options"
                ) as create_pose,
                patch.object(
                    vision.FaceLandmarker, "create_from_options"
                ) as create_face,
            ):
                create_pose.return_value.detect_for_video.return_value = (
                    SimpleNamespace(pose_landmarks=[])
                )
                create_face.return_value.detect_for_video.return_value = (
                    SimpleNamespace(face_blendshapes=[], face_landmarks=[])
                )
                detector = PoseFaceDetector(model_dir=model_dir)
                frame = np.zeros((8, 8, 3), dtype=np.uint8)

                detector.analyze_pose(frame)
                detector.analyze_pose(frame)
                detector.analyze_face(frame)
                detector.analyze_face(frame)

                pose_timestamps = [
                    call.args[1]
                    for call in create_pose.return_value.detect_for_video.call_args_list
                ]
                face_timestamps = [
                    call.args[1]
                    for call in create_face.return_value.detect_for_video.call_args_list
                ]
                self.assertEqual(len(pose_timestamps), 2)
                self.assertEqual(len(face_timestamps), 2)
                self.assertLess(pose_timestamps[0], pose_timestamps[1])
                self.assertLess(face_timestamps[0], face_timestamps[1])
                detector.close()

    def test_at_least_one_detector_must_be_enabled(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            PoseFaceDetector(enable_pose=False, enable_face=False)


if __name__ == "__main__":
    unittest.main()
