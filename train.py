import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
import torch

from adapters.hand_detector import HandDetector
from core.landmarks import (
    FEATURE_DIM_V1,
    FEATURE_DIM_V2,
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    NORMALIZATION_V1,
    NORMALIZATION_V2,
    augment_landmarks,
    normalize_multi_hand_landmarks,
)
from services.trainer import train_landmark_mlp

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = 2

# Canonical 47 mudra classes matching the baseline model and archive dataset
BASE_MUDRA_CLASSES = [
    'Alapadmam', 'Anjali', 'Aralam', 'Ardhachandran', 'Ardhapathaka',
    'Berunda', 'Bramaram', 'Chakra', 'Chandrakala', 'Chaturam',
    'Garuda', 'Hamsapaksha', 'Hamsasyam', 'Kangulam', 'Kapith',
    'Kapotham', 'Karkatta', 'Kartariswastika', 'Katakamukha', 'Katakavardhana',
    'Katrimukha', 'Khatva', 'Kilaka', 'Kurma', 'Matsya',
    'Mayura', 'Mrigasirsha', 'Mukulam', 'Mushti', 'Nagabandha',
    'Padmakosha', 'Pasha', 'Pathaka', 'Pushpaputa', 'Sakata',
    'Samputa', 'Sarpasirsha', 'Shanka', 'Shivalinga', 'Shukatundam',
    'Sikharam', 'Simhamukham', 'Suchi', 'Swastikam', 'Tamarachudam',
    'Trishulam', 'Varaha'
]

# Optional captured-only classes excluded from training by default
OPTIONAL_MUDRA_CLASSES = ['Tripataka']

# Default class list keeps the 47 archive classes in their exact original order
MUDRA_CLASSES = list(BASE_MUDRA_CLASSES)

# The archive uses "Tripathaka"; use the curriculum's canonical "Tripataka"
# label when Tripataka is enabled.
CLASS_NAME_ALIASES = {"Tripathaka": "Tripataka"}


def get_mudra_classes(include_tripataka: bool = False) -> list:
    """Return the active mudra class list (47 by default, 48 with Tripataka)."""
    if not include_tripataka:
        return list(BASE_MUDRA_CLASSES)
    return sorted(BASE_MUDRA_CLASSES + OPTIONAL_MUDRA_CLASSES)


def _read_training_image(image_path: str):
    """Read image paths containing Unicode characters on Windows."""
    try:
        encoded = np.fromfile(image_path, dtype=np.uint8)
    except OSError as exc:
        logger.warning("Failed to read image %s: %s", image_path, exc)
        return None
    if encoded.size == 0:
        logger.warning("Failed to decode empty image file: %s", image_path)
        return None
    try:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        logger.warning("Failed to decode image %s: %s", image_path, exc)
        return None
    if image is None:
        logger.warning("Failed to decode image: %s", image_path)
    return image


def _split_suffix(fname: str) -> str:
    stem = os.path.splitext(os.path.basename(fname))[0]
    match = re.search(r"_(b0|b1|h)$", stem)
    return match.group(1) if match else "orig"


def _normalized_stem(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    stem = re.sub(r"[_-](b0|b1|h)$", "", stem)
    stem = re.sub(r"\([^)]*\)$", "", stem)
    stem = re.sub(r"\s+", "", stem)
    return stem


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _phash(path: str):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    if hasattr(cv2, "img_hash") and hasattr(cv2.img_hash, "pHash"):
        return cv2.img_hash.pHash(image).flatten().astype(np.uint8)
    resized = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).flatten().astype(np.uint8)


def clean_validation_files(
    train_files_by_class: dict,
    val_files_by_class: dict,
    active_classes: list,
    perceptual_threshold: int = 8,
):
    train_files = [
        path
        for class_name in active_classes
        for path in train_files_by_class[class_name]
    ]

    train_stems = {_normalized_stem(path) for path in train_files}
    train_sha = set()
    train_phashes = []

    for path in train_files:
        try:
            train_sha.add(_sha256_file(path))
        except OSError:
            continue
        phash = _phash(path)
        if phash is not None:
            train_phashes.append(phash)

    train_hashes = (
        np.asarray(train_phashes, dtype=np.uint8)
        if train_phashes
        else np.empty((0, 64), dtype=np.uint8)
    )
    lookup = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)
    accepted_stems = set()
    accepted_sha = set()
    accepted_phashes = []
    cleaned = {class_name: [] for class_name in active_classes}
    audit = {
        "stem_overlap": [],
        "exact_duplicate": [],
        "perceptual_duplicate": [],
        "within_validation_duplicate": [],
        "kept": [],
    }

    for class_name in active_classes:
        for path in sorted(val_files_by_class.get(class_name, [])):
            stem = _normalized_stem(path)
            if stem in train_stems:
                audit["stem_overlap"].append(path)
                continue

            try:
                sha = _sha256_file(path)
            except OSError:
                continue
            if sha in train_sha:
                audit["exact_duplicate"].append(path)
                continue
            if sha in accepted_sha:
                audit["within_validation_duplicate"].append(path)
                continue

            phash = _phash(path)
            if phash is not None:
                if len(train_hashes):
                    xor = np.bitwise_xor(train_hashes, phash)
                    if lookup[xor].sum(axis=1).min() <= perceptual_threshold:
                        audit["perceptual_duplicate"].append(path)
                        continue
                if accepted_phashes:
                    other_hashes = np.asarray(accepted_phashes, dtype=np.uint8)
                    xor = np.bitwise_xor(other_hashes, phash)
                    if lookup[xor].sum(axis=1).min() <= perceptual_threshold:
                        audit["within_validation_duplicate"].append(path)
                        continue

            cleaned[class_name].append(path)
            audit["kept"].append(path)
            accepted_stems.add(stem)
            accepted_sha.add(sha)
            if phash is not None:
                accepted_phashes.append(phash)

    return cleaned, audit

def map_filename_to_class(fname: str, sorted_classes: list):
    """Matches filename to mudra class using sorted prefix matching."""
    for c in sorted_classes:
        if fname.lower().startswith(c.lower()):
            return c
    active_classes = set(sorted_classes)
    for filename_prefix, class_name in CLASS_NAME_ALIASES.items():
        if class_name in active_classes and fname.lower().startswith(filename_prefix.lower()):
            return class_name
    return None


def _build_cache_config(
    active_classes: list,
    archive_dir: str,
    capture_dir: str,
    samples_per_class: int,
    val_samples_per_class: int,
    include_tripataka: bool,
    feature_version: str,
    detection_confidence: float,
    presence_confidence: float,
    tracking_confidence: float,
    clean_validation: bool = True,
    perceptual_threshold: int = 8,
) -> dict:
    normalization = (
        NORMALIZATION_V2 if feature_version == FEATURE_VERSION_V2 else NORMALIZATION_V1
    )
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "classes": list(active_classes),
        "feature_version": feature_version,
        "normalization": normalization,
        "archive_dir": os.path.normpath(archive_dir),
        "capture_dir": os.path.normpath(capture_dir),
        "samples_per_class": int(samples_per_class),
        "val_samples_per_class": int(val_samples_per_class),
        "include_tripataka": bool(include_tripataka),
        "detection_confidence": float(detection_confidence),
        "presence_confidence": float(presence_confidence),
        "tracking_confidence": float(tracking_confidence),
        "clean_validation": bool(clean_validation),
        "perceptual_duplicate_hamming_threshold": int(perceptual_threshold),
    }


def _extract_chunk(args):
    """Worker helper for parallel landmark extraction."""
    items, feature_version, det_conf, pres_conf, track_conf = args
    detector = HandDetector(
        static_image_mode=True,
        max_num_hands=2,
        min_hand_detection_confidence=det_conf,
        min_hand_presence_confidence=pres_conf,
        min_tracking_confidence=track_conf,
    )
    results = []
    try:
        for split, c_idx, c_name, img_p in items:
            img = _read_training_image(img_p)
            if img is None:
                results.append((split, c_idx, c_name, img_p, "decode_fail", None, None))
                continue
            all_coords, _ = detector.find_landmarks(img, draw=False)
            hand_count = len(all_coords) if all_coords is not None else 0
            if hand_count == 0:
                results.append((split, c_idx, c_name, img_p, "0_hands", None, None))
                continue
            feat = normalize_multi_hand_landmarks(
                all_coords,
                max_hands=2,
                image_shape=img.shape[:2],
                feature_version=feature_version,
            )
            feat_v1 = normalize_multi_hand_landmarks(
                all_coords,
                max_hands=2,
                image_shape=None,
                feature_version=FEATURE_VERSION_V1,
            )
            status = "2_hands" if hand_count >= 2 else "1_hand"
            results.append((split, c_idx, c_name, img_p, status, feat, feat_v1))
    finally:
        detector.close()
    return results


def _write_extraction_audit(audit_dir: str, active_classes: list, split_stats: dict, file_lists: dict, cache_config: dict):
    os.makedirs(audit_dir, exist_ok=True)
    csv_path = os.path.join(audit_dir, "detection_counts_by_class.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "split", "class", "images_found", "decode_failures",
            "hands_0", "hands_1", "hands_2", "detected_total",
        ])
        for split in ("train", "val"):
            for c_name in active_classes:
                st = split_stats[split][c_name]
                detected = st["1_hand"] + st["2_hands"]
                writer.writerow([
                    split, c_name, st["found"], st["decode_fail"],
                    st["0_hands"], st["1_hand"], st["2_hands"], detected,
                ])

    files_path = os.path.join(audit_dir, "dropped_and_partial_files.json")
    with open(files_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": cache_config,
                "decode_failures": file_lists["decode_fail"],
                "zero_hands": file_lists["0_hands"],
                "one_hand": file_lists["1_hand"],
            },
            f,
            indent=2,
        )
    print(f"[AUDIT] Saved extraction counts to: {csv_path}")
    print(f"[AUDIT] Saved dropped/partial file lists to: {files_path}")


def extract_landmarks_from_archive(
    archive_dir: str = "archive (2)",
    capture_dir: str = "dataset",
    samples_per_class: int = 40,
    val_samples_per_class: int = 10,
    cache_path: str = "outputs/mudra_landmarks_cache_v2.npz",
    force_extract: bool = False,
    include_tripataka: bool = False,
    feature_version: str = FEATURE_VERSION_V2,
    detection_confidence: float = 0.2,
    presence_confidence: float = 0.2,
    tracking_confidence: float = 0.2,
    audit_dir: str = "outputs/phase3_extraction_audit",
    workers: int = 1,
    clean_validation: bool = False,
    perceptual_threshold: int = 8,
    clean_audit_dir: str = "outputs/phase3_clean_validation_audit",
):
    """
    Extracts unaugmented multi-hand landmarks from archive (+ optional captured) images.
    Stores extraction settings and feature_version in the cache and re-extracts
    whenever they differ. Augmentation is applied only during training.
    """
    active_classes = get_mudra_classes(include_tripataka=include_tripataka)
    expected_config = _build_cache_config(
        active_classes=active_classes,
        archive_dir=archive_dir,
        capture_dir=capture_dir,
        samples_per_class=samples_per_class,
        val_samples_per_class=val_samples_per_class,
        include_tripataka=include_tripataka,
        feature_version=feature_version,
        detection_confidence=detection_confidence,
        presence_confidence=presence_confidence,
        tracking_confidence=tracking_confidence,
        clean_validation=clean_validation,
        perceptual_threshold=perceptual_threshold,
    )

    if os.path.exists(cache_path) and not force_extract:
        try:
            with np.load(cache_path, allow_pickle=True) as data:
                if "cache_config_json" in data.files:
                    cached_config = json.loads(str(data["cache_config_json"].item()))
                    if cached_config == expected_config:
                        X_train = torch.tensor(data["X_train"], dtype=torch.float32)
                        y_train = torch.tensor(data["y_train"], dtype=torch.long)
                        X_val = torch.tensor(data["X_val"], dtype=torch.float32)
                        y_val = torch.tensor(data["y_val"], dtype=torch.long)
                        classes = [str(c) for c in data["classes"]]
                        print(
                            f"[CACHE] Loaded valid cache from {cache_path}: "
                            f"Train={len(X_train)}, Val={len(X_val)}, "
                            f"classes={len(classes)}, feature_version={feature_version}"
                        )
                        return X_train, y_train, X_val, y_val, classes
                    print(
                        f"[CACHE] Cache settings/version in {cache_path} differ from "
                        "current request; re-extracting landmarks."
                    )
                else:
                    print(
                        f"[CACHE] Cache {cache_path} has no settings metadata; "
                        "re-extracting landmarks."
                    )
        except Exception as exc:
            logger.warning("Could not read cache %s (%s); re-extracting.", cache_path, exc)

    train_dir = os.path.join(archive_dir, "images", "train")
    val_dir = os.path.join(archive_dir, "images", "val")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    sorted_classes = sorted(active_classes, key=lambda x: len(x), reverse=True)

    def collect_class_files(dir_path):
        grouped = {c: [] for c in active_classes}
        for fname in os.listdir(dir_path):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                c = map_filename_to_class(fname, sorted_classes)
                if c:
                    grouped[c].append(os.path.join(dir_path, fname))
        return grouped

    def collect_captured_files(split):
        grouped = {c: [] for c in active_classes}
        split_dir = os.path.join(capture_dir, split)
        for class_name in active_classes:
            correct_dir = os.path.join(split_dir, class_name, "correct")
            if os.path.isdir(correct_dir):
                grouped[class_name] = [
                    os.path.join(correct_dir, fname)
                    for fname in sorted(os.listdir(correct_dir))
                    if fname.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
        return grouped

    print(f"Scanning archive dataset in: {archive_dir}")
    train_files_by_class = collect_class_files(train_dir)
    val_files_by_class = collect_class_files(val_dir) if os.path.exists(val_dir) else {}
    captured_train_by_class = collect_captured_files("train")
    captured_val_by_class = collect_captured_files("val")

    if clean_validation:
        if captured_val_by_class:
            for class_name in active_classes:
                val_files_by_class.setdefault(class_name, [])
                val_files_by_class[class_name].extend(captured_val_by_class[class_name])
        clean_train_files = {
            class_name: (
                list(train_files_by_class[class_name])
                + list(captured_train_by_class[class_name])
            )
            for class_name in active_classes
        }
        val_files_by_class, clean_audit = clean_validation_files(
            train_files_by_class=clean_train_files,
            val_files_by_class=val_files_by_class,
            active_classes=active_classes,
            perceptual_threshold=perceptual_threshold,
        )
        captured_val_by_class = {class_name: [] for class_name in active_classes}
        if clean_audit_dir:
            os.makedirs(clean_audit_dir, exist_ok=True)
            audit_json = os.path.join(clean_audit_dir, "clean_validation_summary.json")
            audit_csv = os.path.join(clean_audit_dir, "removed_validation_files.csv")
            with open(audit_json, "w", encoding="utf-8") as file:
                json.dump({
                    "configuration": expected_config,
                    "counts": {
                        "stem_overlap": len(clean_audit["stem_overlap"]),
                        "exact_duplicate": len(clean_audit["exact_duplicate"]),
                        "perceptual_duplicate": len(clean_audit["perceptual_duplicate"]),
                        "within_validation_duplicate": len(clean_audit["within_validation_duplicate"]),
                        "kept": len(clean_audit["kept"]),
                    },
                    "kept_by_class": {
                        class_name: len(val_files_by_class.get(class_name, []))
                        for class_name in active_classes
                    },
                }, file, indent=2)
            with open(audit_csv, "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["reason", "path"])
                for reason in ("stem_overlap", "exact_duplicate", "perceptual_duplicate", "within_validation_duplicate"):
                    for path in clean_audit[reason]:
                        writer.writerow([reason, path])
            print(f"[CLEAN] Saved clean-validation audit to: {clean_audit_dir}")

    missing_train_files = [
        class_name
        for class_name in active_classes
        if not train_files_by_class[class_name] and not captured_train_by_class[class_name]
    ]
    if missing_train_files:
        missing = ", ".join(missing_train_files)
        raise ValueError(
            f"No training images found for: {missing}. Capture samples under "
            f"{capture_dir}\\train\\<class>\\correct before training."
        )

    missing_val_files = [
        class_name
        for class_name in active_classes
        if not val_files_by_class.get(class_name) and not captured_val_by_class[class_name]
    ]
    if missing_val_files:
        missing = ", ".join(missing_val_files)
        logger.warning(
            "No clean validation images found for: %s. The class remains available "
            "for training, but its validation recall will have no support.",
            missing,
        )

    # Build worklist across train and val
    items = []
    split_stats = {
        "train": {c: Counter() for c in active_classes},
        "val": {c: Counter() for c in active_classes},
    }
    for c_idx, c_name in enumerate(active_classes):
        archive_train = sorted(train_files_by_class[c_name])
        selected_train = archive_train[:samples_per_class] if samples_per_class > 0 else archive_train
        train_images = selected_train + captured_train_by_class[c_name]
        split_stats["train"][c_name]["found"] = len(train_images)
        for p in train_images:
            items.append(("train", c_idx, c_name, p))

        archive_val = sorted(val_files_by_class.get(c_name, []))
        selected_val = archive_val[:val_samples_per_class] if val_samples_per_class > 0 else archive_val
        val_images = selected_val + captured_val_by_class[c_name]
        split_stats["val"][c_name]["found"] = len(val_images)
        for p in val_images:
            items.append(("val", c_idx, c_name, p))

    print(
        f"Extracting {len(items)} images ({feature_version}, det_conf={detection_confidence}, "
        f"workers={max(1, workers)})..."
    )
    t0 = time.time()
    n_workers = max(1, int(workers))
    raw_results = []
    if n_workers == 1:
        raw_results = _extract_chunk(
            (items, feature_version, detection_confidence, presence_confidence, tracking_confidence)
        )
    else:
        chunks = [items[i::n_workers] for i in range(n_workers)]
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            for part in executor.map(
                _extract_chunk,
                [
                    (chunk, feature_version, detection_confidence, presence_confidence, tracking_confidence)
                    for chunk in chunks
                    if chunk
                ],
            ):
                raw_results.extend(part)
    print(f"Extraction finished in {time.time() - t0:.1f}s")

    X_train_list, y_train_list, train_files_list, train_hc_list = [], [], [], []
    X_val_list, X_val_v1_list, y_val_list, val_files_list, val_suf_list, val_hc_list = [], [], [], [], [], []
    file_lists = {
        "decode_fail": {"train": {c: [] for c in active_classes}, "val": {c: [] for c in active_classes}},
        "0_hands": {"train": {c: [] for c in active_classes}, "val": {c: [] for c in active_classes}},
        "1_hand": {"train": {c: [] for c in active_classes}, "val": {c: [] for c in active_classes}},
    }

    # Deterministic order: sort by (split, c_idx, path)
    raw_results.sort(key=lambda r: (r[0], r[1], r[3]))
    for split, c_idx, c_name, img_p, status, feat, feat_v1 in raw_results:
        split_stats[split][c_name][status] += 1
        if status in file_lists:
            file_lists[status][split][c_name].append(img_p)
        if status in ("decode_fail", "0_hands"):
            continue
        hc = 2 if status == "2_hands" else 1
        if split == "train":
            X_train_list.append(feat)
            y_train_list.append(c_idx)
            train_files_list.append(os.path.basename(img_p))
            train_hc_list.append(hc)
        else:
            X_val_list.append(feat)
            X_val_v1_list.append(feat_v1)
            y_val_list.append(c_idx)
            val_files_list.append(os.path.basename(img_p))
            val_suf_list.append(_split_suffix(img_p))
            val_hc_list.append(hc)

    # Log per-class summary
    total_decode_fail = sum(
        split_stats[sp][c]["decode_fail"] for sp in ("train", "val") for c in active_classes
    )
    for c_idx, c_name in enumerate(active_classes):
        tr = split_stats["train"][c_name]
        va = split_stats["val"][c_name]
        print(
            f"  [{c_idx+1:02d}/{len(active_classes):02d}] {c_name:<16} | "
            f"train: {tr['1_hand']+tr['2_hands']}/{tr['found']} (0h={tr['0_hands']}, 1h={tr['1_hand']}, 2h={tr['2_hands']}) | "
            f"val: {va['1_hand']+va['2_hands']}/{va['found']} (0h={va['0_hands']}, 1h={va['1_hand']}, 2h={va['2_hands']})"
        )
    if total_decode_fail:
        logger.warning("Total image decode failures during extraction: %d", total_decode_fail)

    if audit_dir:
        _write_extraction_audit(audit_dir, active_classes, split_stats, file_lists, expected_config)

    if len(X_train_list) == 0:
        raise ValueError("No hands detected in any training images.")

    trained_class_indices = set(y_train_list)
    missing_train_classes = [
        class_name
        for class_index, class_name in enumerate(active_classes)
        if class_index not in trained_class_indices
    ]
    if missing_train_classes:
        missing = ", ".join(missing_train_classes)
        raise ValueError(
            f"No detected training examples for: {missing}. Add correctly labeled "
            f"images under {capture_dir}\\train\\<class>\\correct before training."
        )

    validated_class_indices = set(y_val_list)
    missing_val_classes = [
        class_name
        for class_index, class_name in enumerate(active_classes)
        if class_index not in validated_class_indices
    ]
    if missing_val_classes:
        missing = ", ".join(missing_val_classes)
        logger.warning(
            "No detected validation examples for: %s. Training will preserve these "
            "classes, but they will have no validation support.",
            missing,
        )

    feat_dim = FEATURE_DIM_V2 if feature_version == FEATURE_VERSION_V2 else FEATURE_DIM_V1
    X_train_np = np.array(X_train_list, dtype=np.float32)
    y_train_np = np.array(y_train_list, dtype=np.int64)
    X_val_np = np.array(X_val_list, dtype=np.float32) if X_val_list else np.empty((0, feat_dim), dtype=np.float32)
    X_val_v1_np = np.array(X_val_v1_list, dtype=np.float32) if X_val_v1_list else np.empty((0, FEATURE_DIM_V1), dtype=np.float32)
    y_val_np = np.array(y_val_list, dtype=np.int64) if y_val_list else np.empty((0,), dtype=np.int64)

    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_train=X_train_np,
        y_train=y_train_np,
        train_files=np.array(train_files_list),
        train_hand_counts=np.array(train_hc_list, dtype=np.int8),
        X_val=X_val_np,
        X_val_v1=X_val_v1_np,
        y_val=y_val_np,
        val_files=np.array(val_files_list),
        val_suffixes=np.array(val_suf_list),
        val_hand_counts=np.array(val_hc_list, dtype=np.int8),
        classes=np.array(active_classes),
        cache_config_json=np.array(json.dumps(expected_config)),
    )
    print(f"[CACHE] Saved versioned landmarks cache to {cache_path}")

    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    X_val = torch.tensor(X_val_np, dtype=torch.float32) if len(X_val_np) > 0 else None
    y_val = torch.tensor(y_val_np, dtype=torch.long) if len(y_val_np) > 0 else None

    return X_train, y_train, X_val, y_val, active_classes


def main():
    parser = argparse.ArgumentParser(description="Train Mudra Landmark Classifier")
    parser.add_argument("--archive-dir", type=str, default="archive (2)", help="Path to archive dataset directory")
    parser.add_argument("--capture-dir", type=str, default="dataset", help="Path to captured gesture images")
    parser.add_argument("--samples-per-class", type=int, default=40, help="Max train images sampled per mudra class (0 = all)")
    parser.add_argument("--val-samples", type=int, default=10, help="Max val images sampled per mudra class (0 = all)")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--force-extract", action="store_true", help="Force re-extraction of landmarks from images")
    parser.add_argument("--include-tripataka", action="store_true", help="Include captured-only Tripataka class (48 classes)")
    parser.add_argument("--model-dir", type=str, default="outputs/models/phase3_clean/mudra_mlp_v2", help="Output directory for trained model")
    parser.add_argument("--cache-path", type=str, default="outputs/mudra_landmarks_cache_phase3_clean_v2.npz", help="Path to versioned landmark cache")
    parser.add_argument("--no-clean-validation", action="store_true", help="Disable stem, exact, and perceptual validation cleaning")
    parser.add_argument("--perceptual-threshold", type=int, default=8, help="Maximum pHash Hamming distance for duplicate detection")
    parser.add_argument(
        "--feature-version",
        choices=[FEATURE_VERSION_V1, FEATURE_VERSION_V2],
        default=FEATURE_VERSION_V2,
        help="Landmark feature version",
    )
    parser.add_argument(
        "--loss-mode",
        choices=["unweighted", "weighted_loss", "balanced_sampling"],
        default="unweighted",
        help="Class imbalance strategy (choose weighted_loss OR balanced_sampling, never both)",
    )
    parser.add_argument("--detection-confidence", type=float, default=0.2, help="MediaPipe detection/presence/tracking confidence")
    parser.add_argument("--max-rotation-deg", type=float, default=15.0, help="Max training rotation augmentation in degrees")
    parser.add_argument("--jitter-std", type=float, default=0.015, help="Training Gaussian jitter std")
    parser.add_argument("--no-augment", action="store_true", help="Disable training-time landmark augmentation")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel worker processes for extraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training")
    parser.add_argument("--sync-default", action="store_true", help="Also copy trained weights to outputs/models/landmark_mlp")
    args = parser.parse_args()

    active_classes = get_mudra_classes(include_tripataka=args.include_tripataka)

    print("=" * 60)
    print(
        f"   ARUNODAYA: {len(active_classes)}-CLASS "
        "BHARATANATYAM MUDRA TRAINING PIPELINE"
    )
    print("=" * 60)

    X_train, y_train, X_val, y_val, classes = extract_landmarks_from_archive(
        archive_dir=args.archive_dir,
        capture_dir=args.capture_dir,
        samples_per_class=args.samples_per_class,
        val_samples_per_class=args.val_samples,
        cache_path=args.cache_path,
        force_extract=args.force_extract,
        include_tripataka=args.include_tripataka,
        feature_version=args.feature_version,
        detection_confidence=args.detection_confidence,
        presence_confidence=args.detection_confidence,
        tracking_confidence=args.detection_confidence,
        workers=args.workers,
        clean_validation=not args.no_clean_validation,
        perceptual_threshold=args.perceptual_threshold,
    )

    augment_fn = None
    if not args.no_augment:
        augment_fn = partial(
            augment_landmarks,
            jitter_std=args.jitter_std,
            max_rotation_deg=args.max_rotation_deg,
            mirror_prob=0.0,  # archive already contains _h flipped images
        )

    extra_meta = {
        "detection_confidence": float(args.detection_confidence),
        "presence_confidence": float(args.detection_confidence),
        "tracking_confidence": float(args.detection_confidence),
        "augmentation": None if args.no_augment else {
            "max_rotation_deg": float(args.max_rotation_deg),
            "jitter_std": float(args.jitter_std),
            "mirror_prob": 0.0,
        },
        "samples_per_class": int(args.samples_per_class),
        "val_samples_per_class": int(args.val_samples),
        "cache_path": args.cache_path,
    }

    model_path, meta_path = train_landmark_mlp(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        classes=classes,
        output_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        feature_version=args.feature_version,
        loss_mode=args.loss_mode,
        augment_fn=augment_fn,
        seed=args.seed,
        extra_meta=extra_meta,
    )

    default_dir = "outputs/models/landmark_mlp"
    if args.sync_default and os.path.normpath(args.model_dir) != os.path.normpath(default_dir):
        os.makedirs(default_dir, exist_ok=True)
        shutil.copy(model_path, os.path.join(default_dir, "model.pt"))
        shutil.copy(meta_path, os.path.join(default_dir, "meta.json"))
        print(f"[OK] Synced production weights to: {default_dir}")
    else:
        print(f"[INFO] Left default model directory untouched: {default_dir}")

    print("\n" + "=" * 60)
    print("   TRAINING COMPLETE: Mudra model ready for evaluation!")
    print("=" * 60)


if __name__ == "__main__":
    main()
