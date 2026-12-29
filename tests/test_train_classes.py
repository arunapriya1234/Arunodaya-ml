import unittest
import os
import tempfile

import cv2
import numpy as np

from train import (
    MUDRA_CLASSES,
    _read_training_image,
    get_mudra_classes,
    map_filename_to_class,
)


class TrainingClassTests(unittest.TestCase):
    def test_default_mudra_classes_keep_47_classes_without_tripataka(self):
        self.assertEqual(len(MUDRA_CLASSES), 47)
        self.assertNotIn("Tripataka", MUDRA_CLASSES)

    def test_archive_tripathaka_maps_to_canonical_tripataka_class_when_enabled(self):
        classes_48 = get_mudra_classes(include_tripataka=True)
        sorted_classes = sorted(classes_48, key=len, reverse=True)

        self.assertEqual(len(classes_48), 48)
        self.assertIn("Tripataka", classes_48)
        self.assertEqual(
            map_filename_to_class("Tripathaka_001.jpg", sorted_classes),
            "Tripataka",
        )

    def test_tripathaka_is_not_mapped_when_tripataka_is_excluded(self):
        sorted_classes = sorted(MUDRA_CLASSES, key=len, reverse=True)

        self.assertIsNone(
            map_filename_to_class("Tripathaka_001.jpg", sorted_classes)
        )

    def test_canonical_tripataka_filename_maps_directly_when_enabled(self):
        classes_48 = get_mudra_classes(include_tripataka=True)
        sorted_classes = sorted(classes_48, key=len, reverse=True)

        self.assertEqual(
            map_filename_to_class("Tripataka_001.jpg", sorted_classes),
            "Tripataka",
        )

    def test_training_image_reader_handles_unicode_paths(self):
        image = np.full((8, 12, 3), 127, dtype=np.uint8)
        encoded, jpeg = cv2.imencode(".jpg", image)
        self.assertTrue(encoded)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "Swastika\u200bm.jpg")
            jpeg.tofile(path)

            decoded = _read_training_image(path)

        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, image.shape)

    def test_training_image_reader_logs_and_returns_none_for_invalid_files(self):
        with tempfile.TemporaryDirectory() as directory:
            empty_path = os.path.join(directory, "empty.jpg")
            corrupt_path = os.path.join(directory, "corrupt.jpg")
            with open(empty_path, "wb"):
                pass
            with open(corrupt_path, "wb") as handle:
                handle.write(b"not-a-jpeg")

            with self.assertLogs("train", level="WARNING") as logs:
                self.assertIsNone(_read_training_image(empty_path))
                self.assertIsNone(_read_training_image(corrupt_path))

        self.assertEqual(len(logs.output), 2)


if __name__ == "__main__":
    unittest.main()
