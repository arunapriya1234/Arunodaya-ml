import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch
from werkzeug.security import generate_password_hash

import main as main_module
import scripts.live_inference as live_inference
import test_images
from core.model import LandmarkMLP
from services.account_store import connect_database
from services.practice_analyzer import PracticeAnalyzer
from services.predictor import GesturePredictor
from services.trainer import train_landmark_mlp
from web_app import create_app


class Phase1TrainerTests(unittest.TestCase):
    def test_trainer_deep_copies_best_weights_and_records_best_epoch(self):
        torch.manual_seed(0)
        n_per_class = 24
        X_train = torch.cat([
            torch.randn(n_per_class, 126) + 2.0,
            torch.randn(n_per_class, 126) - 2.0,
        ])
        y_train = torch.cat([
            torch.zeros(n_per_class, dtype=torch.long),
            torch.ones(n_per_class, dtype=torch.long),
        ])
        X_val = torch.cat([
            torch.randn(10, 126) + 2.0,
            torch.randn(10, 126) - 2.0,
        ])
        y_val = torch.cat([
            torch.zeros(10, dtype=torch.long),
            torch.ones(10, dtype=torch.long),
        ])

        with tempfile.TemporaryDirectory() as output_dir:
            model_path, meta_path = train_landmark_mlp(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                classes=["A", "B"],
                output_dir=output_dir,
                epochs=6,
                batch_size=16,
                lr=0.01,
            )
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)

            self.assertIn("best_epoch", meta)
            self.assertIsInstance(meta["best_epoch"], int)
            self.assertGreaterEqual(meta["best_epoch"], 1)
            self.assertLessEqual(meta["best_epoch"], 6)

            model = LandmarkMLP(input_dim=126, num_classes=2)
            model.load_state_dict(
                torch.load(model_path, map_location="cpu", weights_only=True)
            )
            model.eval()
            with torch.no_grad():
                preds = model(X_val).argmax(dim=1)
            recomputed_acc = (preds == y_val).float().mean().item() * 100.0
            self.assertAlmostEqual(recomputed_acc, meta["best_val_accuracy"], places=4)


class Phase1PredictorAndCallerTests(unittest.TestCase):
    def test_missing_meta_raises_file_not_found_with_path(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with self.assertRaises(FileNotFoundError) as ctx:
                GesturePredictor(model_dir=model_dir)
            self.assertIn("meta.json", str(ctx.exception))
            self.assertIn(model_dir, str(ctx.exception))

    def test_missing_model_weights_raises_file_not_found_with_path(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with open(os.path.join(model_dir, "meta.json"), "w", encoding="utf-8") as handle:
                json.dump({"input_dim": 126, "classes": ["Pathaka"]}, handle)
            with self.assertRaises(FileNotFoundError) as ctx:
                GesturePredictor(model_dir=model_dir)
            self.assertIn("model.pt", str(ctx.exception))
            self.assertIn(model_dir, str(ctx.exception))

    def test_live_inference_handles_missing_model_cleanly(self):
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as model_dir:
            with contextlib.redirect_stdout(stdout):
                live_inference.run_live_inference(model_dir=model_dir)
        self.assertIn("meta.json", stdout.getvalue())

    def test_live_inference_uses_two_hands_and_unpacks_three_values(self):
        fake_predictor = MagicMock()
        fake_predictor.predict.return_value = (
            "Pathaka",
            0.91,
            [("Pathaka", 0.91), ("Mushti", 0.05), ("Suchi", 0.02)],
        )
        fake_detector = MagicMock()
        dummy_frame = np.zeros((100, 120, 3), dtype=np.uint8)
        fake_detector.find_landmarks.return_value = (
            [np.zeros((21, 3), dtype=np.float32)],
            dummy_frame.copy(),
        )
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, dummy_frame)

        with patch.object(live_inference, "GesturePredictor", return_value=fake_predictor), \
             patch.object(live_inference, "HandDetector", return_value=fake_detector) as detector_cls, \
             patch.object(live_inference.cv2, "VideoCapture", return_value=fake_cap), \
             patch.object(live_inference.cv2, "imshow"), \
             patch.object(live_inference.cv2, "waitKey", return_value=ord("q")), \
             patch.object(live_inference.cv2, "destroyAllWindows"), \
             patch.object(live_inference.cv2, "putText") as put_text:
            live_inference.run_live_inference(model_dir="unused")

        detector_cls.assert_called_once_with(static_image_mode=False, max_num_hands=2)
        fake_predictor.predict.assert_called_once()
        rendered_texts = [call.args[1] for call in put_text.call_args_list]
        self.assertTrue(any("Pathaka" in text for text in rendered_texts))
        self.assertFalse(any("CORRECT" in text or "INCORRECT" in text for text in rendered_texts))
        fake_cap.release.assert_called_once()
        fake_detector.close.assert_called_once()

    def test_main_handles_missing_model_cleanly(self):
        fake_cap = MagicMock()
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as model_dir:
            with patch("sys.argv", ["main.py", "--model-dir", model_dir]), \
                 patch.object(main_module, "open_camera", return_value=fake_cap), \
                 patch.object(main_module.cv2, "destroyAllWindows"), \
                 contextlib.redirect_stdout(stdout):
                main_module.main()
        self.assertIn("meta.json", stdout.getvalue())
        fake_cap.release.assert_called_once()

    def test_test_images_handles_missing_model_cleanly(self):
        stdout = io.StringIO()
        with patch.object(
            test_images,
            "GesturePredictor",
            side_effect=FileNotFoundError("Mudra model weights file not found: missing/model.pt"),
        ), contextlib.redirect_stdout(stdout):
            test_images.test_mudras(val_dir="unused")
        self.assertIn("missing/model.pt", stdout.getvalue())

    def test_test_images_unicode_reader_and_decode_failure_logging(self):
        image = np.full((8, 12, 3), 200, dtype=np.uint8)
        encoded, jpeg = cv2.imencode(".jpg", image)
        self.assertTrue(encoded)

        with tempfile.TemporaryDirectory() as directory:
            unicode_path = os.path.join(directory, "Swastika\u200bm.jpg")
            corrupt_path = os.path.join(directory, "broken.jpg")
            jpeg.tofile(unicode_path)
            with open(corrupt_path, "wb") as handle:
                handle.write(b"invalid")

            decoded = test_images._read_image(unicode_path)
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape, image.shape)

            with self.assertLogs("test_images", level="WARNING") as logs:
                self.assertIsNone(test_images._read_image(corrupt_path))
            self.assertEqual(len(logs.output), 1)


class Phase1FlaskHastaUnavailableTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = os.path.join(self.temp_dir.name, "test.sqlite3")
        self.missing_model_dir = os.path.join(self.temp_dir.name, "missing_model")

        fake_hand_detector = MagicMock()
        fake_pose_face_detector = MagicMock()
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        fake_pose_face_detector.analyze_face.return_value = ([], frame.copy())
        fake_pose_face_detector.analyze_pose.return_value = (None, frame.copy())
        fake_pose_face_detector.analyze.return_value = (None, [], frame.copy())

        def analyzer_factory(model_dir):
            with patch("services.practice_analyzer.HandDetector", return_value=fake_hand_detector), \
                 patch("services.practice_analyzer.PoseFaceDetector", return_value=fake_pose_face_detector):
                return PracticeAnalyzer(model_dir=self.missing_model_dir)

        self.app = create_app(
            analyzer_factory,
            database_path=self.database_path,
            secret_key="test-secret",
        )
        self.app.config["TESTING"] = True
        self.app.config["WTF_CSRF_ENABLED"] = False
        self.client = self.app.test_client()

        connection = connect_database(self.database_path)
        connection.execute(
            """
            INSERT INTO users(email, password_hash, display_name, dance_form, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "student@example.com",
                generate_password_hash("secure-test-password", method="scrypt"),
                "Test Student",
                "bharatanatyam",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.commit()
        connection.close()
        self.client.post(
            "/login",
            data={"email": "student@example.com", "password": "secure-test-password"},
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _jpeg_bytes(self):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        return io.BytesIO(buf.tobytes())

    def test_only_hasta_reports_unavailable_when_model_missing(self):
        classes_resp = self.client.get("/api/classes")
        self.assertEqual(classes_resp.status_code, 503)
        self.assertIn("meta.json", classes_resp.get_json()["error"])
        self.assertFalse(classes_resp.get_json()["hasta_available"])

        hasta_resp = self.client.post(
            "/api/modules/hasta/frame",
            data={"frame": (self._jpeg_bytes(), "frame.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(hasta_resp.status_code, 503)
        self.assertIn("meta.json", hasta_resp.get_json()["error"])

        navarasa_resp = self.client.post(
            "/api/modules/navarasa/frame",
            data={"frame": (self._jpeg_bytes(), "frame.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(navarasa_resp.status_code, 200)
        self.assertEqual(navarasa_resp.get_json()["module"], "navarasa")

        posture_resp = self.client.post(
            "/api/modules/posture/frame",
            data={"frame": (self._jpeg_bytes(), "frame.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(posture_resp.status_code, 200)
        self.assertEqual(posture_resp.get_json()["module"], "posture")

        studio_resp = self.client.post(
            "/api/frame",
            data={
                "frame": (self._jpeg_bytes(), "frame.jpg"),
                "session_id": "test-session",
                "target_mudra": "Pathaka",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(studio_resp.status_code, 200)
        payload = studio_resp.get_json()
        self.assertEqual(payload["mudra"], "UNAVAILABLE")
        self.assertEqual(payload["mudra_status"], "UNAVAILABLE")
        self.assertIn("meta.json", payload["mudra_error"])
        self.assertIn("posture", payload)
        self.assertIn("expression", payload)


if __name__ == "__main__":
    unittest.main()
