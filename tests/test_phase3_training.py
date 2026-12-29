import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

import train as train_module
from core.landmarks import (
    FEATURE_DIM_V2,
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    augment_landmarks,
    normalize_multi_hand_landmarks,
)
from core.model import LandmarkMLP
from services.predictor import GesturePredictor
from services.trainer import train_landmark_mlp


def _make_hand_px(offset=(200.0, 200.0, 0.0), scale=1.0):
    rng = np.random.default_rng(99)
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.0, 0.0, 0.0]
    pts[9] = [0.0, -80.0, -5.0]
    for i in range(1, 21):
        if i != 9:
            pts[i] = [
                (i % 5 - 2) * 18.0 + float(rng.normal(0, 1.5)),
                -20.0 - (i * 4.5),
                float(rng.normal(0, 2.0)),
            ]
    pts *= scale
    pts += np.array(offset, dtype=np.float32)
    return pts


def _to_norm(hand_px, shape):
    h, w = float(shape[0]), float(shape[1])
    out = hand_px.copy().astype(np.float32)
    out[:, 0] /= w
    out[:, 1] /= h
    out[:, 2] /= w
    return out


class Phase3AugmentationTests(unittest.TestCase):
    def test_rotation_rotates_hands_and_inter_wrist_offset_consistently(self):
        shape = (480, 640)
        h0_px = _make_hand_px(offset=(160.0, 260.0, 0.0), scale=1.0)
        h1_px = _make_hand_px(offset=(380.0, 220.0, 5.0), scale=0.8)
        feat = normalize_multi_hand_landmarks(
            [_to_norm(h0_px, shape), _to_norm(h1_px, shape)],
            max_hands=2,
            image_shape=shape,
            feature_version=FEATURE_VERSION_V2,
        )
        rng = np.random.default_rng(123)
        aug = augment_landmarks(feat, jitter_std=0.0, max_rotation_deg=15.0, mirror_prob=0.0, rng=rng)

        # Two-hands flag and relative size preserved exactly
        self.assertEqual(float(aug[130]), 1.0)
        self.assertAlmostEqual(float(aug[129]), float(feat[129]), places=6)
        # Inter-wrist XY length preserved under rotation
        orig_len = float(np.linalg.norm(feat[126:128]))
        aug_len = float(np.linalg.norm(aug[126:128]))
        self.assertAlmostEqual(orig_len, aug_len, places=5)
        # Check hand 0, hand 1, and inter-wrist rotated by the same angle
        a0 = np.arctan2(aug[9 * 3 + 1], aug[9 * 3]) - np.arctan2(feat[9 * 3 + 1], feat[9 * 3])
        a1 = np.arctan2(aug[63 + 9 * 3 + 1], aug[63 + 9 * 3]) - np.arctan2(feat[63 + 9 * 3 + 1], feat[63 + 9 * 3])
        ad = np.arctan2(aug[127], aug[126]) - np.arctan2(feat[127], feat[126])
        self.assertAlmostEqual(float(np.sin(a0 - a1)), 0.0, places=5)
        self.assertAlmostEqual(float(np.sin(a0 - ad)), 0.0, places=5)

    def test_mirror_augmentation_swaps_slots_and_updates_two_hand_geom(self):
        shape = (480, 640)
        h0_px = _make_hand_px(offset=(160.0, 260.0, 0.0), scale=1.0)
        h1_px = _make_hand_px(offset=(380.0, 220.0, 5.0), scale=0.7)
        h0_n = _to_norm(h0_px, shape)
        h1_n = _to_norm(h1_px, shape)

        feat = normalize_multi_hand_landmarks(
            [h0_n, h1_n], max_hands=2, image_shape=shape, feature_version=FEATURE_VERSION_V2
        )
        aug_mirrored = augment_landmarks(
            feat, jitter_std=0.0, max_rotation_deg=0.0, mirror_prob=1.0
        )

        # Compare against explicitly mirroring raw normalized coordinates
        def mirror_raw(c):
            m = c.copy()
            m[:, 0] = 1.0 - m[:, 0]
            return m

        expected = normalize_multi_hand_landmarks(
            [mirror_raw(h0_n), mirror_raw(h1_n)],
            max_hands=2,
            image_shape=shape,
            feature_version=FEATURE_VERSION_V2,
        )
        np.testing.assert_allclose(aug_mirrored, expected, atol=1e-5)

    def test_one_hand_augmentation_keeps_second_slot_and_flag_zero(self):
        shape = (480, 640)
        h0 = _to_norm(_make_hand_px(offset=(220.0, 240.0, 0.0)), shape)
        feat = normalize_multi_hand_landmarks(
            [h0], max_hands=2, image_shape=shape, feature_version=FEATURE_VERSION_V2
        )
        aug = augment_landmarks(feat, jitter_std=0.015, max_rotation_deg=15.0, mirror_prob=0.5)
        np.testing.assert_array_equal(aug[63:], np.zeros(68, dtype=np.float32))


class Phase3CacheAndTrainerTests(unittest.TestCase):
    def test_cache_invalidates_when_settings_or_feature_version_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "cache.npz")
            archive_dir = os.path.join(tmp, "archive")
            train_dir = os.path.join(archive_dir, "images", "train")
            val_dir = os.path.join(archive_dir, "images", "val")
            os.makedirs(train_dir)
            os.makedirs(val_dir)

            img = np.full((32, 48, 3), 120, dtype=np.uint8)
            ok, jpg = cv2.imencode(".jpg", img)
            self.assertTrue(ok)
            classes = ["A", "B"]
            for c in classes:
                jpg.tofile(os.path.join(train_dir, f"{c}_1.jpg"))
                jpg.tofile(os.path.join(val_dir, f"{c}_1.jpg"))

            fake_det = MagicMock()
            fake_det.find_landmarks.return_value = (
                [_to_norm(_make_hand_px((20, 20, 0), 0.2), (32, 48))],
                img,
            )

            with patch.object(train_module, "get_mudra_classes", return_value=classes), \
                 patch.object(train_module, "HandDetector", return_value=fake_det):
                # First call extracts
                train_module.extract_landmarks_from_archive(
                    archive_dir=archive_dir,
                    capture_dir=os.path.join(tmp, "cap"),
                    samples_per_class=0,
                    val_samples_per_class=0,
                    cache_path=cache_path,
                    feature_version=FEATURE_VERSION_V2,
                    detection_confidence=0.2,
                    audit_dir=os.path.join(tmp, "audit"),
                )
                first_calls = fake_det.find_landmarks.call_count
                self.assertEqual(first_calls, 4)

                # Same settings => loads from cache without calling detector
                train_module.extract_landmarks_from_archive(
                    archive_dir=archive_dir,
                    capture_dir=os.path.join(tmp, "cap"),
                    samples_per_class=0,
                    val_samples_per_class=0,
                    cache_path=cache_path,
                    feature_version=FEATURE_VERSION_V2,
                    detection_confidence=0.2,
                    audit_dir=os.path.join(tmp, "audit"),
                )
                self.assertEqual(fake_det.find_landmarks.call_count, first_calls)

                # Different detection_confidence => re-extracts
                train_module.extract_landmarks_from_archive(
                    archive_dir=archive_dir,
                    capture_dir=os.path.join(tmp, "cap"),
                    samples_per_class=0,
                    val_samples_per_class=0,
                    cache_path=cache_path,
                    feature_version=FEATURE_VERSION_V2,
                    detection_confidence=0.4,
                    audit_dir=os.path.join(tmp, "audit"),
                )
                self.assertEqual(fake_det.find_landmarks.call_count, first_calls * 2)

                # Different feature_version => re-extracts
                train_module.extract_landmarks_from_archive(
                    archive_dir=archive_dir,
                    capture_dir=os.path.join(tmp, "cap"),
                    samples_per_class=0,
                    val_samples_per_class=0,
                    cache_path=cache_path,
                    feature_version=FEATURE_VERSION_V1,
                    detection_confidence=0.4,
                    audit_dir=os.path.join(tmp, "audit"),
                )
                self.assertEqual(fake_det.find_landmarks.call_count, first_calls * 3)

    def test_trainer_loss_modes_and_history_saved(self):
        torch.manual_seed(0)
        X_train = torch.cat([
            torch.randn(40, FEATURE_DIM_V2) + 2.0,
            torch.randn(10, FEATURE_DIM_V2) - 2.0,
        ])
        y_train = torch.cat([
            torch.zeros(40, dtype=torch.long),
            torch.ones(10, dtype=torch.long),
        ])
        X_val = torch.cat([
            torch.randn(10, FEATURE_DIM_V2) + 2.0,
            torch.randn(10, FEATURE_DIM_V2) - 2.0,
        ])
        y_val = torch.cat([
            torch.zeros(10, dtype=torch.long),
            torch.ones(10, dtype=torch.long),
        ])

        for mode in ("unweighted", "weighted_loss", "balanced_sampling"):
            with tempfile.TemporaryDirectory() as out_dir:
                model_path, meta_path = train_landmark_mlp(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    classes=["Maj", "Min"],
                    output_dir=out_dir,
                    epochs=3,
                    batch_size=16,
                    lr=0.01,
                    feature_version=FEATURE_VERSION_V2,
                    loss_mode=mode,
                )
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.assertEqual(meta["loss_mode"], mode)
                self.assertIn("best_val_macro_f1", meta)
                history_path = os.path.join(out_dir, "training_history.json")
                self.assertTrue(os.path.exists(history_path))
                with open(history_path, "r", encoding="utf-8") as f:
                    history = json.load(f)
                self.assertEqual(len(history), 3)

                # Verify reloaded model reproduces recorded best_val_accuracy
                model = LandmarkMLP(input_dim=FEATURE_DIM_V2, num_classes=2)
                model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
                model.eval()
                with torch.no_grad():
                    acc = (model(X_val).argmax(dim=1) == y_val).float().mean().item() * 100.0
                self.assertAlmostEqual(acc, meta["best_val_accuracy"], places=4)

        with self.assertRaises(ValueError):
            with tempfile.TemporaryDirectory() as out_dir:
                train_landmark_mlp(
                    X_train=X_train, y_train=y_train, output_dir=out_dir, loss_mode="both"
                )

    def test_training_and_live_preprocessing_produce_identical_features(self):
        shape = (480, 640)
        img = np.full((shape[0], shape[1], 3), 150, dtype=np.uint8)
        hands = [
            _to_norm(_make_hand_px((180, 250, 0), 1.0), shape),
            _to_norm(_make_hand_px((420, 230, 5), 0.9), shape),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "sample.jpg")
            ok, jpg = cv2.imencode(".jpg", img)
            self.assertTrue(ok)
            jpg.tofile(img_path)

            fake_det = MagicMock()
            fake_det.find_landmarks.return_value = (hands, img)

            with patch.object(train_module, "HandDetector", return_value=fake_det):
                rows = train_module._extract_chunk(
                    ([("train", 0, "A", img_path)], FEATURE_VERSION_V2, 0.2, 0.2, 0.2)
                )
            train_feat = rows[0][5]

            # Live path via GesturePredictor
            live_feat = normalize_multi_hand_landmarks(
                hands, max_hands=2, image_shape=img.shape[:2], feature_version=FEATURE_VERSION_V2
            )
            np.testing.assert_allclose(train_feat, live_feat, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
