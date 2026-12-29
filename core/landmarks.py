import numpy as np

FEATURE_VERSION_V1 = "v1_raw_126"
FEATURE_VERSION_V2 = "v2_aspect_rel_131"
NORMALIZATION_V1 = "wrist_origin_middle_mcp_scale_multi_hand"
NORMALIZATION_V2 = "aspect_corrected_wrist_origin_two_hand_geom_v2"
FEATURE_DIM_V1 = 126
FEATURE_DIM_V2 = 131


def _apply_aspect_correction(coords: np.ndarray, image_shape=None) -> np.ndarray:
    """
    Convert normalized MediaPipe landmarks into a common isotropic scale
    (x and z by width, y by height) when image_shape=(height, width, ...) is given.

    For square images (height == width), this applies a uniform scale that cancels
    out during wrist/middle-MCP normalization, leaving square-image features unchanged.
    """
    corrected = np.array(coords, dtype=np.float32, copy=True)
    if image_shape is None:
        return corrected
    if len(image_shape) < 2:
        raise ValueError(f"image_shape must contain (height, width), got {image_shape!r}")
    height = float(image_shape[0])
    width = float(image_shape[1])
    if height <= 0.0 or width <= 0.0:
        raise ValueError(f"image_shape dimensions must be positive, got {image_shape!r}")
    corrected[:, 0] *= width
    corrected[:, 1] *= height
    corrected[:, 2] *= width
    return corrected


def normalize_landmarks(landmarks_3d: np.ndarray, image_shape=None) -> np.ndarray:
    """
    Normalizes 21 3D hand keypoints for translation and scale invariance.

    Input: Array of shape (21, 3) representing (x, y, z) coordinates.
    Optional image_shape=(height, width, ...) applies isotropic aspect-ratio correction
    before wrist/scale normalization.
    Output: Flattened 1D array of shape (63,) normalized.
    """
    if landmarks_3d is None or len(landmarks_3d) != 21:
        return np.zeros(63, dtype=np.float32)

    coords = _apply_aspect_correction(landmarks_3d, image_shape=image_shape)

    # 1. Translation Invariance: Shift wrist (landmark 0) to origin (0, 0, 0)
    wrist = coords[0].copy()
    coords -= wrist

    # 2. Scale Invariance: Scale by distance from wrist (0) to middle finger MCP (9)
    dist = float(np.linalg.norm(coords[9]))
    if dist > 1e-6:
        coords /= dist

    # Flatten (21, 3) into (63,)
    return np.nan_to_num(coords.flatten(), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def normalize_multi_hand_landmarks(
    all_coords,
    max_hands: int = 2,
    image_shape=None,
    feature_version: str = FEATURE_VERSION_V1,
) -> np.ndarray:
    """
    Normalizes up to max_hands (default 2) hands into a single feature vector.
    Hands are sorted by wrist x-coordinate for consistent left-to-right ordering.

    - feature_version=FEATURE_VERSION_V1 (default):
        126-dim vector (63 per hand, zero-padded), preserving backward compatibility
        with the legacy model.
    - feature_version=FEATURE_VERSION_V2:
        131-dim vector for max_hands=2:
          [0:63]    hand slot 0 normalized landmarks (aspect-corrected if image_shape given)
          [63:126]  hand slot 1 normalized landmarks (zeros if < 2 hands)
          [126:129] inter-wrist offset (wrist_1 - wrist_0) / mean_hand_scale
          [129]     relative hand size s1 / (s0 + s1) in (0, 1) (0.0 if < 2 hands)
          [130]     two-hands-present flag (1.0 if 2 hands, else 0.0)
    """
    if feature_version not in (FEATURE_VERSION_V1, FEATURE_VERSION_V2):
        raise ValueError(f"Unsupported feature_version: {feature_version!r}")

    if feature_version == FEATURE_VERSION_V2 and max_hands != 2:
        raise ValueError(
            f"feature_version={FEATURE_VERSION_V2!r} requires max_hands=2, got {max_hands}"
        )

    vector_len = FEATURE_DIM_V2 if feature_version == FEATURE_VERSION_V2 else max_hands * 63
    if all_coords is None or len(all_coords) == 0:
        return np.zeros(vector_len, dtype=np.float32)

    valid_hands = [c for c in all_coords if c is not None and len(c) == 21]
    if not valid_hands:
        return np.zeros(vector_len, dtype=np.float32)

    # Sort detected hands horizontally by wrist X coordinate (landmark 0)
    sorted_hands = sorted(valid_hands, key=lambda c: c[0][0])[:max_hands]

    feats = [normalize_landmarks(hand_coords, image_shape=image_shape) for hand_coords in sorted_hands]

    # Pad missing hands with zeros
    while len(feats) < max_hands:
        feats.append(np.zeros(63, dtype=np.float32))

    if feature_version == FEATURE_VERSION_V1:
        return np.concatenate(feats).astype(np.float32)

    # Two-hand geometry features (v2): inter-wrist offset, relative size, presence flag
    two_hand_geom = np.zeros(5, dtype=np.float32)
    if len(sorted_hands) == 2:
        c0 = _apply_aspect_correction(sorted_hands[0], image_shape=image_shape)
        c1 = _apply_aspect_correction(sorted_hands[1], image_shape=image_shape)
        s0 = float(np.linalg.norm(c0[9] - c0[0]))
        s1 = float(np.linalg.norm(c1[9] - c1[0]))
        mean_scale = 0.5 * (s0 + s1)
        if mean_scale > 1e-6:
            two_hand_geom[0:3] = (c1[0] - c0[0]) / mean_scale
        size_sum = s0 + s1
        if size_sum > 1e-6:
            two_hand_geom[3] = s1 / size_sum
        two_hand_geom[4] = 1.0

    result = np.concatenate(feats + [two_hand_geom]).astype(np.float32)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _rotate_xy_inplace(points: np.ndarray, cos_a: float, sin_a: float) -> None:
    """Apply an in-plane 2D rotation around the origin to columns (x, y)."""
    x = points[..., 0].copy()
    y = points[..., 1].copy()
    points[..., 0] = cos_a * x - sin_a * y
    points[..., 1] = sin_a * x + cos_a * y


def augment_landmarks(
    features: np.ndarray,
    jitter_std: float = 0.015,
    max_rotation_deg: float = 15.0,
    scale_jitter: float = 0.0,
    mirror_prob: float = 0.0,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Applies training-only augmentation to a normalized landmark vector
    (supports 63-dim single-hand, 126-dim v1 dual-hand, and 131-dim v2 dual-hand):
      - Optional horizontal mirroring (default mirror_prob=0.0 because archive has _h).
        When mirroring a 2-hand vector, swaps hand slots to preserve wrist-x order
        and updates v2 inter-wrist offset and relative size consistently.
      - Small in-plane rotation ([-max_rotation_deg, +max_rotation_deg]), also
        rotating the v2 inter-wrist offset.
      - Optional uniform scale jitter and subtle Gaussian jitter on non-zero
        hand landmarks. Preserves the binary v2 two-hands-present flag exactly.
    """
    generator = rng if rng is not None else np.random.default_rng()
    aug = np.array(features, dtype=np.float32, copy=True)
    dim = aug.shape[0]
    is_v2 = dim == FEATURE_DIM_V2
    is_v1 = dim == FEATURE_DIM_V1

    if is_v2 or is_v1:
        h0 = aug[0:63].reshape(21, 3)
        h1 = aug[63:126].reshape(21, 3)
        h0_present = bool(np.any(h0 != 0.0))
        h1_present = bool(np.any(h1 != 0.0))
        two_hands = (aug[130] > 0.5) if is_v2 else (h0_present and h1_present)

        # 1. Optional horizontal mirroring (x -> -x, swap slots if 2 hands)
        if mirror_prob > 0.0 and generator.random() < mirror_prob:
            if h0_present:
                h0[:, 0] = -h0[:, 0]
            if h1_present:
                h1[:, 0] = -h1[:, 0]
            if two_hands:
                tmp = h0.copy()
                h0[:] = h1
                h1[:] = tmp
                if is_v2:
                    # After x -> -x and swapping slots (0 <-> 1):
                    # new_w1 - new_w0 = (-w0_x, w0_y, w0_z) - (-w1_x, w1_y, w1_z)
                    #                 = (+dx, -dy, -dz)
                    aug[127] = -aug[127]
                    aug[128] = -aug[128]
                    aug[129] = 1.0 - aug[129]

        # 2. Small in-plane rotation (same angle for both hands and inter-wrist offset)
        if max_rotation_deg > 0.0:
            angle_rad = float(np.deg2rad(generator.uniform(-max_rotation_deg, max_rotation_deg)))
            cos_a = float(np.cos(angle_rad))
            sin_a = float(np.sin(angle_rad))
            if h0_present:
                _rotate_xy_inplace(h0, cos_a, sin_a)
            if h1_present:
                _rotate_xy_inplace(h1, cos_a, sin_a)
            if is_v2 and two_hands:
                _rotate_xy_inplace(aug[126:128], cos_a, sin_a)

        # 3. Optional uniform scale jitter (keeps binary flag exact)
        if scale_jitter > 0.0:
            factor = float(generator.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
            if h0_present:
                h0 *= factor
            if h1_present:
                h1 *= factor

        # 4. Gaussian jitter on non-zero landmark coordinates only
        if jitter_std > 0.0:
            lm_slice = aug[0:126]
            mask = lm_slice != 0.0
            noise = generator.normal(0.0, jitter_std, size=lm_slice.shape).astype(np.float32)
            lm_slice[mask] += noise[mask]
            if is_v2 and two_hands:
                offset_noise = generator.normal(0.0, jitter_std, size=3).astype(np.float32)
                aug[126:129] += offset_noise

        return np.nan_to_num(aug, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Single-hand (63-dim) or arbitrary fallback
    if dim == 63 and np.any(aug != 0.0):
        hand = aug.reshape(21, 3)
        if mirror_prob > 0.0 and generator.random() < mirror_prob:
            hand[:, 0] = -hand[:, 0]
        if max_rotation_deg > 0.0:
            angle_rad = float(np.deg2rad(generator.uniform(-max_rotation_deg, max_rotation_deg)))
            _rotate_xy_inplace(hand, float(np.cos(angle_rad)), float(np.sin(angle_rad)))
        if scale_jitter > 0.0:
            factor = float(generator.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
            hand *= factor
    if jitter_std > 0.0:
        mask = aug != 0.0
        noise = generator.normal(0.0, jitter_std, size=aug.shape).astype(np.float32)
        aug[mask] += noise[mask]
    return np.nan_to_num(aug, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
