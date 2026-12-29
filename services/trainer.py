import copy
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from core.landmarks import (
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    NORMALIZATION_V1,
    NORMALIZATION_V2,
)
from core.model import LandmarkMLP


class _AugmentedLandmarkDataset(Dataset):
    """Applies training-only augmentation on-the-fly without altering validation data."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor, augment_fn=None):
        self.features = features
        self.labels = labels
        self.augment_fn = augment_fn

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        x = self.features[index]
        if self.augment_fn is not None:
            x_np = self.augment_fn(x.numpy())
            x = torch.from_numpy(np.asarray(x_np, dtype=np.float32))
        return x, self.labels[index]


def train_landmark_mlp(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor = None,
    y_val: torch.Tensor = None,
    classes: list = None,
    output_dir: str = "outputs/models/mudra_mlp",
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 0.001,
    feature_version: str = FEATURE_VERSION_V1,
    normalization: str = None,
    loss_mode: str = "unweighted",
    augment_fn=None,
    seed: int = 42,
    extra_meta: dict = None,
):
    """
    Trains LandmarkMLP model and saves weights (model.pt), metadata (meta.json),
    and per-epoch history (training_history.json).

    loss_mode must be one of:
      - "unweighted": standard CrossEntropyLoss with shuffled DataLoader
      - "weighted_loss": inverse-frequency class weights in CrossEntropyLoss (shuffled)
      - "balanced_sampling": WeightedRandomSampler with unweighted CrossEntropyLoss
    """
    if loss_mode not in ("unweighted", "weighted_loss", "balanced_sampling"):
        raise ValueError(
            f"Invalid loss_mode {loss_mode!r}. Expected 'unweighted', "
            "'weighted_loss', or 'balanced_sampling'."
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    if classes is None:
        num_classes = int(torch.max(y_train).item()) + 1
        classes = [f"Class_{i}" for i in range(num_classes)]
    else:
        num_classes = len(classes)

    input_dim = X_train.shape[1]

    # Compute class counts for optional imbalance handling (never both!)
    counts = torch.bincount(y_train, minlength=num_classes).float()
    present_mask = counts > 0
    num_present = float(present_mask.sum().item()) if present_mask.any() else 1.0
    class_weights = torch.zeros(num_classes, dtype=torch.float32)
    class_weights[present_mask] = float(len(y_train)) / (num_present * counts[present_mask])

    train_dataset = _AugmentedLandmarkDataset(X_train, y_train, augment_fn=augment_fn)
    if loss_mode == "balanced_sampling":
        sample_weights = class_weights[y_train].double()
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(y_train),
            replacement=True,
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        criterion = nn.CrossEntropyLoss()
    elif loss_mode == "weighted_loss":
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()

    val_criterion = nn.CrossEntropyLoss()
    val_loader = None
    if X_val is not None and y_val is not None and len(X_val) > 0:
        val_dataset = TensorDataset(X_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = LandmarkMLP(input_dim=input_dim, num_classes=num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"--- Starting Landmark MLP Training ---")
    print(f"Input Dim: {input_dim} | Classes: {num_classes} | Train samples: {len(X_train)} | Val samples: {len(X_val) if X_val is not None else 0}")
    print(f"Epochs: {epochs} | Batch size: {batch_size} | Learning rate: {lr} | Loss mode: {loss_mode} | Seed: {seed}")

    best_val_acc = 0.0
    best_val_macro_f1 = 0.0
    best_train_acc = 0.0
    best_epoch = 0
    best_model_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_x.size(0)
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

        scheduler.step()
        train_loss = running_loss / total
        train_acc = (correct / total) * 100.0

        epoch_record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_acc / 100.0),
            "validation_loss": None,
            "validation_accuracy": None,
            "validation_macro_f1": None,
        }

        val_info = ""
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            all_v_true = []
            all_v_pred = []
            with torch.no_grad():
                for vx, vy in val_loader:
                    v_out = model(vx)
                    v_loss = val_criterion(v_out, vy)
                    val_loss += v_loss.item() * vx.size(0)
                    _, v_pred = torch.max(v_out, 1)
                    val_total += vy.size(0)
                    val_correct += (v_pred == vy).sum().item()
                    all_v_true.append(vy.numpy())
                    all_v_pred.append(v_pred.numpy())

            cur_val_loss = val_loss / val_total
            cur_val_acc = (val_correct / val_total) * 100.0
            v_true_np = np.concatenate(all_v_true)
            v_pred_np = np.concatenate(all_v_pred)
            cur_val_f1 = float(
                f1_score(
                    v_true_np,
                    v_pred_np,
                    labels=np.arange(num_classes),
                    average="macro",
                    zero_division=0,
                )
            )
            epoch_record["validation_loss"] = float(cur_val_loss)
            epoch_record["validation_accuracy"] = float(cur_val_acc / 100.0)
            epoch_record["validation_macro_f1"] = cur_val_f1
            val_info = f" | Val Loss: {cur_val_loss:.4f} | Val Acc: {cur_val_acc:.2f}% | Macro F1: {cur_val_f1:.4f}"

            if cur_val_acc >= best_val_acc:
                best_val_acc = cur_val_acc
                best_val_macro_f1 = cur_val_f1
                best_epoch = epoch
                best_model_state = copy.deepcopy(model.state_dict())
        else:
            if train_acc >= best_train_acc:
                best_train_acc = train_acc
                best_epoch = epoch
                best_model_state = copy.deepcopy(model.state_dict())

        history.append(epoch_record)

        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%{val_info}")

    # Use best model state if available
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Save Model Weights
    model_path = os.path.join(output_dir, "model.pt")
    torch.save(model.state_dict(), model_path)

    # Save Training History
    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Save Metadata
    if normalization is None:
        normalization = (
            NORMALIZATION_V2
            if feature_version == FEATURE_VERSION_V2
            else NORMALIZATION_V1
        )
    meta_path = os.path.join(output_dir, "meta.json")
    meta_data = {
        "model_type": "landmark_mlp",
        "input_dim": input_dim,
        "num_classes": num_classes,
        "classes": classes,
        "feature_version": feature_version,
        "normalization": normalization,
        "loss_mode": loss_mode,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "best_epoch": best_epoch if best_epoch > 0 else None,
        "best_val_accuracy": float(best_val_acc) if val_loader is not None else None,
        "best_val_macro_f1": float(best_val_macro_f1) if val_loader is not None else None,
        "final_train_accuracy": float(train_acc)
    }
    if extra_meta:
        meta_data.update(extra_meta)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2)

    print(f"\n[OK] Saved model weights to: {model_path}")
    print(f"[OK] Saved metadata to: {meta_path}")
    print(f"[OK] Saved training history to: {history_path}")
    return model_path, meta_path
