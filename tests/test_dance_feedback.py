import unittest
from types import SimpleNamespace

from services.dance_feedback import AramandiTimer, analyze_pose, identify_navarasa
from services.pitch_tracker import nearest_swara


def make_landmarks(points):
    landmarks = [SimpleNamespace(x=0.0, y=0.0, visibility=1.0) for _ in range(33)]
    for index, (x, y) in points.items():
        landmarks[index] = SimpleNamespace(x=x, y=y, visibility=1.0)
    return landmarks


class DanceFeedbackTests(unittest.TestCase):
    def test_aramandi_passes_with_bent_balanced_knees_and_wide_stance(self):
        landmarks = make_landmarks(
            {
                11: (0.35, 0.30), 12: (0.65, 0.30),
                23: (0.42, 0.55), 24: (0.58, 0.55),
                25: (0.30, 0.72), 26: (0.70, 0.72),
                27: (0.42, 0.90), 28: (0.58, 0.90),
            }
        )

        feedback = analyze_pose(landmarks)

        self.assertTrue(feedback.posture_ok)
        self.assertTrue(feedback.aramandi_ok)
        self.assertEqual(feedback.aramandi_message, "Aramandi held")

    def test_straight_knees_do_not_count_as_aramandi(self):
        landmarks = make_landmarks(
            {
                11: (0.35, 0.30), 12: (0.65, 0.30),
                23: (0.42, 0.55), 24: (0.58, 0.55),
                25: (0.40, 0.68), 26: (0.60, 0.68),
                27: (0.40, 0.90), 28: (0.60, 0.90),
            }
        )

        self.assertFalse(analyze_pose(landmarks).aramandi_ok)

    def test_timer_pauses_when_pose_is_incorrect(self):
        timer = AramandiTimer()

        timer.update(True, 2.0)
        elapsed = timer.update(False, 5.0)

        self.assertEqual(elapsed, 2.0)

    def test_missing_face_is_not_reported_as_shanta(self):
        self.assertEqual(identify_navarasa([]), ("No face detected", 0.0))

    def test_neutral_face_is_reported_as_neutral_cues_not_shanta(self):
        blendshapes = [
            SimpleNamespace(category_name="eyeBlinkLeft", score=0.02),
            SimpleNamespace(category_name="eyeBlinkRight", score=0.02),
        ]

        self.assertEqual(identify_navarasa(blendshapes), ("Neutral facial cues", 0.0))

    def test_strong_combined_facial_cues_produce_cautious_rasa_estimates(self):
        expected_by_expression = {
            "Sringara": {
                "mouthSmileLeft": 0.9, "mouthSmileRight": 0.9,
                "eyeSquintLeft": 0.8, "eyeSquintRight": 0.8, "jawOpen": 0.05,
            },
            "Hasya": {
                "mouthSmileLeft": 0.9, "mouthSmileRight": 0.9,
                "jawOpen": 0.9,
            },
            "Karuna": {
                "mouthFrownLeft": 0.9, "mouthFrownRight": 0.9,
                "browInnerUp": 0.85,
            },
            "Raudra": {
                "browDownLeft": 0.9, "browDownRight": 0.9,
                "mouthPressLeft": 0.9, "mouthPressRight": 0.9,
            },
            "Veera": {
                "browDownLeft": 0.9, "browDownRight": 0.9,
                "eyeSquintLeft": 0.85, "eyeSquintRight": 0.85,
                "mouthPressLeft": 0.05, "mouthPressRight": 0.05,
            },
            "Bhayanaka": {
                "eyeWideLeft": 0.9, "eyeWideRight": 0.9, "jawOpen": 0.9,
            },
            "Bibhatsa": {
                "noseSneerLeft": 0.9, "noseSneerRight": 0.9,
                "mouthUpperUpLeft": 0.85, "mouthUpperUpRight": 0.85,
            },
            "Adbhuta": {
                "eyeWideLeft": 0.9, "eyeWideRight": 0.9,
                "jawOpen": 0.3, "browInnerUp": 0.9,
            },
        }

        for expected, feature_scores in expected_by_expression.items():
            with self.subTest(expected=expected):
                blendshapes = [
                    SimpleNamespace(category_name=name, score=score)
                    for name, score in feature_scores.items()
                ]
                label, cue_strength = identify_navarasa(blendshapes)
                self.assertEqual(label, expected)
                self.assertGreater(cue_strength, 0.35)
                self.assertLessEqual(cue_strength, 1.0)

    def test_weak_or_overlapping_cues_are_uncertain(self):
        weak_cues = [
            SimpleNamespace(category_name="mouthSmileLeft", score=0.25),
            SimpleNamespace(category_name="mouthSmileRight", score=0.25),
        ]
        ambiguous_smile = [
            SimpleNamespace(category_name="mouthSmileLeft", score=0.9),
            SimpleNamespace(category_name="mouthSmileRight", score=0.9),
        ]

        self.assertEqual(identify_navarasa(weak_cues)[0], "Uncertain facial cues")
        self.assertEqual(identify_navarasa(ambiguous_smile)[0], "Uncertain facial cues")

    def test_nearest_swara_tracks_reference_and_perfect_fifth(self):
        self.assertEqual(nearest_swara(240.0), ("Sa", 0.0))
        swara, cents = nearest_swara(240.0 * 2 ** (7 / 12))
        self.assertEqual(swara, "Pa")
        self.assertAlmostEqual(cents, 0.0, places=8)

    def test_nearest_swara_rejects_invalid_frequency(self):
        with self.assertRaises(ValueError):
            nearest_swara(0)


if __name__ == "__main__":
    unittest.main()
