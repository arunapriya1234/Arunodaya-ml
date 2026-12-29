import json
import os
import tempfile
import unittest

import numpy as np
import torch

from core.landmarks import (
    FEATURE_DIM_V1,
    FEATURE_DIM_V2,
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    NORMALIZATION_V2,
    normalize_landmarks,
    normalize_multi_hand_landmarks,
)
from core.model import LandmarkMLP
from services.predictor import GesturePredictor
from services.trainer import train_landmark_mlp


def _make_hand_px(offset=(200.0, 200.0, 0.0), scale=1.0):
    """Create a deterministic 21-point synthetic hand in pixel coordinates."""
    rng = np.random.default_rng(123)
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


def _to_mediapipe_norm(hand_px, image_shape):
    """Convert pixel coords to MediaPipe normalized coords (x/W, y/H, z/W)."""
    h, w = float(image_shape[0]), float(image_shape[1])
    out = hand_px.copy().astype(np.float32)
    out[:, 0] /= w
    out[:, 1] /= h
    out[:, 2] /= w
    return out


class Phase2LandmarkTests(unittest.TestCase):
    def test_translation_and_uniform_scale_invariance_v1_and_v2(self):
        h0_px = _make_hand_px(offset=(120.0, 220.0, 0.0), scale=1.0)
        h1_px = _make_hand_px(offset=(340.0, 210.0, 10.0), scale=0.85)
        shape = (480, 640)

        base_hands = [_to_mediapipe_norm(h0_px, shape), _to_mediapipe_norm(h1_px, shape)]
        shifted_hands = [
            _to_mediapipe_norm(h0_px + np.array([75.0, -40.0, 15.0], dtype=np.float32), shape),
            _to_mediapipe_norm(h1_px + np.array([75.0, -40.0, 15.0], dtype=np.float32), shape),
        ]
        # Scale both hands around origin (same relative inter-wrist distance in hand-size units)
        scaled_hands = [
            _to_mediapipe_norm(h0_px * 1.75, shape),
            _to_mediapipe_norm(h1_px * 1.75, shape),
        ]

        for version in (FEATURE_VERSION_V1, FEATURE_VERSION_V2):
            f_base = normalize_multi_hand_landmarks(
                base_hands, max_hands=2, image_shape=shape, feature_version=version
            )
            f_shift = normalize_multi_hand_landmarks(
                shifted_hands, max_hands=2, image_shape=shape, feature_version=version
            )
            f_scale = normalize_multi_hand_landmarks(
                scaled_hands, max_hands=2, image_shape=shape, feature_version=version
            )
            np.testing.assert_allclose(f_base, f_shift, atol=1e-5)
            np.testing.assert_allclose(f_base, f_scale, atol=1e-5)

    def test_square_image_features_unchanged_by_aspect_correction(self):
        h0 = _to_mediapipe_norm(_make_hand_px(offset=(180.0, 240.0, 0.0)), (416, 416))
        h1 = _to_mediapipe_norm(_make_hand_px(offset=(300.0, 240.0, 0.0)), (416, 416))

        no_shape_single = normalize_landmarks(h0, image_shape=None)
        sq_shape_single = normalize_landmarks(h0, image_shape=(416, 416))
        np.testing.assert_allclose(no_shape_single, sq_shape_single, atol=1e-6)

        no_shape_v2 = normalize_multi_hand_landmarks(
            [h0, h1], max_hands=2, image_shape=None, feature_version=FEATURE_VERSION_V2
        )
        sq_shape_v2 = normalize_multi_hand_landmarks(
            [h0, h1], max_hands=2, image_shape=(416, 416), feature_version=FEATURE_VERSION_V2
        )
        np.testing.assert_allclose(no_shape_v2, sq_shape_v2, atol=1e-6)

    def test_same_pixel_space_hand_matches_across_4_3_and_16_9(self):
        h0_px = _make_hand_px(offset=(200.0, 260.0, 0.0), scale=1.0)
        h1_px = _make_hand_px(offset=(410.0, 240.0, -8.0), scale=0.9)

        shape_4_3 = (480, 640)
        shape_16_9 = (720, 1280)

        hands_4_3 = [_to_mediapipe_norm(h0_px, shape_4_3), _to_mediapipe_norm(h1_px, shape_4_3)]
        hands_16_9 = [_to_mediapipe_norm(h0_px, shape_16_9), _to_mediapipe_norm(h1_px, shape_16_9)]

        f_4_3 = normalize_multi_hand_landmarks(
            hands_4_3, max_hands=2, image_shape=shape_4_3, feature_version=FEATURE_VERSION_V2
        )
        f_16_9 = normalize_multi_hand_landmarks(
            hands_16_9, max_hands=2, image_shape=shape_16_9, feature_version=FEATURE_VERSION_V2
        )
        np.testing.assert_allclose(f_4_3, f_16_9, atol=1e-5)

        # Without aspect correction, 4:3 and 16:9 must differ
        f_4_3_raw = normalize_multi_hand_landmarks(
            hands_4_3, max_hands=2, image_shape=None, feature_version=FEATURE_VERSION_V1
        )
        f_16_9_raw = normalize_multi_hand_landmarks(
            hands_16_9, max_hands=2, image_shape=None, feature_version=FEATURE_VERSION_V1
        )
        self.assertGreater(float(np.max(np.abs(f_4_3_raw - f_16_9_raw))), 0.05)

    def test_two_hand_distance_size_and_presence_features(self):
        shape = (480, 640)
        h0 = _to_mediapipe_norm(_make_hand_px(offset=(150.0, 250.0, 0.0), scale=1.0), shape)
        h1_close = _to_mediapipe_norm(_make_hand_px(offset=(250.0, 250.0, 0.0), scale=1.0), shape)
        h1_far = _to_mediapipe_norm(_make_hand_px(offset=(450.0, 250.0, 0.0), scale=1.0), shape)
        h1_small = _to_mediapipe_norm(_make_hand_px(offset=(450.0, 250.0, 0.0), scale=0.5), shape)

        f_close = normalize_multi_hand_landmarks(
            [h0, h1_close], max_hands=2, image_shape=shape, feature_version=FEATURE_VERSION_V2
        )
        f_far = normalize_multi_hand_landmarks(
            [h0, h1_far], max_hands=2, image_shape=shape, feature_version=FEATURE_VERSION_V2
        )
        f_small = normalize_multi_hand_landmarks(
            [h0, h1_small], max_hands=2, image_shape=shape, feature_version=FEATURE_VERSION_V2
        )

        # Per-hand features stay the same; inter-wrist dx changes strictly
        np.testing.assert_allclose(f_close[:126], f_far[:126], atol=1e-5)
        self.assertGreater(float(f_far[126]), float(f_close[126]))
        # Equal scales => rel_size = 0.5; smaller second hand => rel_size < 0.5
        self.assertAlmostEqual(float(f_far[129]), 0.5, places=5)
        self.assertLess(float(f_small[129]), 0.4)
        # Two-hands-present flag
        self.assertEqual(float(f_far[130]), 1.0)

    def test_no_hand_one_hand_two_hand_shapes_without_nan(self):
        shape = (480, 640)
        h0 = _to_mediapipe_norm(_make_hand_px(offset=(180.0, 240.0, 0.0)), shape)
        h1 = _to_mediapipe_norm(_make_hand_px(offset=(380.0, 240.0, 0.0)), shape)

        for coords in (None, [], [h0], [h0, h1]):
            f1 = normalize_multi_hand_landmarks(
                coords, max_hands=2, image_shape=None, feature_version=FEATURE_VERSION_V1
            )
            f2 = normalize_multi_hand_landmarks(
                coords, max_hands=2, image_shape=shape, feature_version=FEATURE_VERSION_V2
            )
            self.assertEqual(f1.shape, (FEATURE_DIM_V1,))
            self.assertEqual(f2.shape, (FEATURE_DIM_V2,))
            self.assertFalse(np.isnan(f1).any())
            self.assertFalse(np.isinf(f1).any())
            self.assertFalse(np.isnan(f2).any())
            self.assertFalse(np.isinf(f2).any())

        # Single hand has zero two-hand geometry & flag == 0.0
        f_one = normalize_multi_hand_landmarks(
            [h0], max_hands=2, image_shape=shape, feature_version=FEATURE_VERSION_V2
        )
        np.testing.assert_array_equal(f_one[63:], np.zeros(68, dtype=np.float32))


class Phase2PredictorCompatibilityTests(unittest.TestCase):
    def test_v2_model_metadata_and_predictor_match_preprocessing(self):
        torch.manual_seed(7)
        X_train = torch.randn(32, FEATURE_DIM_V2)
        y_train = torch.tensor([i % 2 for i in range(32)], dtype=torch.long)
        X_val = torch.randn(10, FEATURE_DIM_V2)
        y_val = torch.tensor([i % 2 for i in range(10)], dtype=torch.long)

        with tempfile.TemporaryDirectory() as out_dir:
            _, meta_path = train_landmark_mlp(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                classes=["A", "B"],
                output_dir=out_dir,
                epochs=2,
                batch_size=16,
                feature_version=FEATURE_VERSION_V2,
            )
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            self.assertEqual(meta["feature_version"], FEATURE_VERSION_V2)
            self.assertEqual(meta["normalization"], NORMALIZATION_V2)
            self.assertEqual(meta["input_dim"], FEATURE_DIM_V2)

            predictor = GesturePredictor(model_dir=out_dir, confidence_threshold=0.0)
            self.assertEqual(predictor.feature_version, FEATURE_VERSION_V2)

            shape = (720, 1280)
            hands = [
                _to_mediapipe_norm(_make_hand_px(offset=(250.0, 360.0, 0.0)), shape),
                _to_mediapipe_norm(_make_hand_px(offset=(650.0, 360.0, 0.0)), shape),
            ]
            label, conf, top3 = predictor.predict(hands, image_shape=shape)

            expected_feat = normalize_multi_hand_landmarks(
                hands, max_hands=2, image_shape=shape, feature_version=FEATURE_VERSION_V2
            )
            with torch.no_grad():
                probs = torch.softmax(
                    predictor.model(torch.from_numpy(expected_feat).unsqueeze(0)), dim=1
                )[0]
            exp_conf, exp_idx = torch.max(probs, dim=0)
            self.assertEqual(label, predictor.classes[exp_idx.item()])
            self.assertAlmostEqual(conf, float(exp_conf.item()), places=5)
            self.assertEqual(len(top3), 2)

    def test_legacy_v1_model_still_loads_and_matches_old_features(self):
        legacy_dir = os.path.join("outputs", "models", "landmark_mlp")
        if not (
            os.path.exists(os.path.join(legacy_dir, "meta.json"))
            and os.path.exists(os.path.join(legacy_dir, "model.pt"))
        ):
            self.skipTest("Legacy model not present locally")

        predictor = GesturePredictor(model_dir=legacy_dir, confidence_threshold=0.0)
        self.assertEqual(predictor.feature_version, FEATURE_VERSION_V1)
        self.assertEqual(predictor.input_dim, FEATURE_DIM_V1)

        hands = [
            _to_mediapipe_norm(_make_hand_px(offset=(200.0, 240.0, 0.0)), (480, 640)),
            _to_mediapipe_norm(_make_hand_px(offset=(420.0, 240.0, 0.0)), (480, 640)),
        ]
        # Passing image_shape must NOT alter legacy v1 model predictions
        r_none = predictor.predict(hands, image_shape=None)
        r_4_3 = predictor.predict(hands, image_shape=(480, 640))
        r_16_9 = predictor.predict(hands, image_shape=(720, 1280))
        self.assertEqual(r_none[0], r_4_3[0])
        self.assertEqual(r_none[0], r_16_9[0])
        self.assertAlmostEqual(r_none[1], r_4_3[1], places=6)
        self.assertAlmostEqual(r_none[1], r_16_9[1], places=6)

        # Also check against legacy cached validation features if present
        cache_path = os.path.join("outputs", "mudra_landmarks_cache.npz")
        if os.path.exists(cache_path):
            with np.load(cache_path, allow_pickle=True) as data:
                x0 = torch.tensor(data["X_val"][:5], dtype=torch.float32)
            with torch.no_grad():
                logits = predictor.model(x0)
            self.assertEqual(logits.shape, (5, len(predictor.classes)))
            self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
