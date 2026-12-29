import os
import json
import torch
import numpy as np
from core.model import LandmarkMLP
from core.landmarks import (
    FEATURE_DIM_V1,
    FEATURE_DIM_V2,
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    normalize_landmarks,
    normalize_multi_hand_landmarks,
)

class GesturePredictor:
    """
    Inference Engine: Loads model weights and metadata, then evaluates live hand landmarks
    for real-time Mudra / Gesture Classification.
    """
    def __init__(self, model_dir: str = "outputs/models/mudra_mlp", confidence_threshold: float = 0.50):
        self.confidence_threshold = confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        meta_path = os.path.join(model_dir, "meta.json")
        model_path = os.path.join(model_dir, "model.pt")
        
        # Load metadata
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Mudra model metadata file not found: {meta_path}"
            )
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Mudra model weights file not found: {model_path}"
            )

        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        classes = self.meta.get("classes")
        if not isinstance(classes, list) or len(classes) == 0:
            raise ValueError(
                f"Mudra model metadata has invalid or empty 'classes': {meta_path}"
            )
        input_dim = self.meta.get("input_dim")
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(
                f"Mudra model metadata has invalid 'input_dim': {meta_path}"
            )

        feature_version = self.meta.get("feature_version")
        if feature_version is None:
            feature_version = (
                FEATURE_VERSION_V2 if input_dim == FEATURE_DIM_V2 else FEATURE_VERSION_V1
            )
        if feature_version not in (FEATURE_VERSION_V1, FEATURE_VERSION_V2):
            raise ValueError(
                f"Unsupported feature_version {feature_version!r} in {meta_path}"
            )
        if feature_version == FEATURE_VERSION_V2 and input_dim != FEATURE_DIM_V2:
            raise ValueError(
                f"Model metadata mismatch in {meta_path}: "
                f"feature_version={feature_version!r} expects input_dim={FEATURE_DIM_V2}, "
                f"got {input_dim}"
            )

        self.classes = classes
        self.input_dim = input_dim
        self.feature_version = feature_version

        # Load PyTorch model
        self.model = LandmarkMLP(input_dim=self.input_dim, num_classes=len(self.classes))
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device, weights_only=True)
        )
        print(
            f"Loaded predictor model weights from: {model_path} "
            f"({len(self.classes)} classes, {self.feature_version})"
        )

        self.model.to(self.device)
        self.model.eval()

    def predict(self, hand_coords, image_shape=None):
        """
        Predicts mudra class from hand coordinates.
        Accepts:
          - all_coords: list of numpy arrays, one per detected hand [(21, 3), ...]
          - or single hand array: shape (21, 3)
          - optional image_shape=(height, width, ...) used by v2 aspect-corrected models
        Returns: (predicted_class_name, confidence, top3_list)
        """
        if hand_coords is None:
            return "NO HAND DETECTED", 0.0, []

        # Convert single hand format to list if needed
        if isinstance(hand_coords, np.ndarray) and hand_coords.shape == (21, 3):
            hand_list = [hand_coords]
        elif isinstance(hand_coords, list) and len(hand_coords) > 0:
            hand_list = hand_coords
        else:
            return "NO HAND DETECTED", 0.0, []

        # Feature normalization matched to the loaded model's feature_version
        if self.feature_version == FEATURE_VERSION_V2:
            feat = normalize_multi_hand_landmarks(
                hand_list,
                max_hands=2,
                image_shape=image_shape,
                feature_version=FEATURE_VERSION_V2,
            )
        elif self.input_dim == FEATURE_DIM_V1:
            # Preserve exact legacy v1 preprocessing for old 126-dim models
            feat = normalize_multi_hand_landmarks(
                hand_list,
                max_hands=2,
                image_shape=None,
                feature_version=FEATURE_VERSION_V1,
            )
        else:
            feat = normalize_landmarks(hand_list[0], image_shape=image_shape)

        tensor_x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor_x)
            probabilities = torch.softmax(logits, dim=1)[0]
            conf, pred_idx = torch.max(probabilities, dim=0)

            # Top 3 candidates
            topk_vals, topk_indices = torch.topk(probabilities, k=min(3, len(self.classes)))
            top3 = [(self.classes[idx.item()], float(val.item())) for val, idx in zip(topk_vals, topk_indices)]

        confidence = conf.item()
        pred_label = self.classes[pred_idx.item()]

        if confidence < self.confidence_threshold:
            return "UNCERTAIN", confidence, top3

        return pred_label, confidence, top3
