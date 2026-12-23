import unittest
import os
import tempfile

import cv2
import numpy as np

from train import MUDRA_CLASSES, _read_training_image, map_filename_to_class


class TrainingClassTests(unittest.TestCase):
    def test_archive_tripathaka_maps_to_canonical_tripataka_class(self):
        sorted_classes = sorted(MUDRA_CLASSES, key=len, reverse=True)

        self.assertEqual(len(MUDRA_CLASSES), 48)
        self.assertIn("Tripataka", MUDRA_CLASSES)
        self.assertEqual(
            map_filename_to_class("Tripathaka_001.jpg", sorted_classes),
            "Tripataka",
        )

    def test_canonical_tripataka_filename_maps_directly(self):
        sorted_classes = sorted(MUDRA_CLASSES, key=len, reverse=True)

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


if __name__ == "__main__":
    unittest.main()
