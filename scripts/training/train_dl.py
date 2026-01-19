#!/usr/bin/env python3
"""
Deep Learning Training Script with Live Dashboard Support
Trains ResNet18 with real-time metrics logging for the dashboard.
"""

import os

# MUST be set before importing torch for deterministic CUDA operations
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import sys
import json
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# Add src to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    RAW_DATA_DIR,
    REPRO_CONFIG,
    DATASET_CONFIG,
    PREPROCESS_CONFIG
)
from src.utils.reproducibility import set_all_seeds
from src.data.loader import (
    load_chest_xray_kaggle,
    split_stratified,
    load_combined_datasets
)
from src.models.deep_learning import (
    PneumoniaResNet,
    ChestXRayDataset,
    EarlyStopping,
    check_torch_available,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dashboard state file
DASHBOARD_STATE_FILE = PROJECT_ROOT / "logs" / "training_state.json"
DASHBOARD_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)


class FocalLoss(nn.Module):
    """
    Focal Loss for handling severe class imbalance.
    Focuses on hard-to-classify examples by down-weighting easy ones.

    Paper: "Focal Loss for Dense Object Detection" (Lin et al., 2017)

    Args:
        alpha: Weighting factor for class balance (can be tensor for per-class weights)
        gamma: Focusing parameter - higher values focus more on hard examples
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, weight=self.alpha, reduction="none"
        )
        pt = torch.exp(-ce_loss)  # Probability of correct class
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


def create_session_folder(base_dir: Path = None) -> Path:
    """
    Create a timestamped session folder for this training run.

    Returns:
        Path to the new session folder
    """
    if base_dir is None:
        base_dir = PROJECT_ROOT / "artifacts" / "models" / "dl"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = base_dir / f"session_{timestamp}"
    session_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Created session folder: {session_dir}")
    return session_dir


def find_best_model(base_dir: Path = None) -> tuple:
    """
    Find the current best model by looking for -BEST suffix or highest val_auc.

    Returns:
        Tuple of (model_path, val_auc) or (None, 0.0) if no model found
    """

    if base_dir is None:
        base_dir = PROJECT_ROOT / "artifacts" / "models" / "dl"

    if not base_dir.exists():
        return None, 0.0

    # First, look for folders with -BEST suffix
    best_folders = list(base_dir.glob("*-BEST"))
    if best_folders:
        for folder in sorted(best_folders, reverse=True):
            model_path = folder / "resnet18_best.pth"
            if model_path.exists():
                try:
                    checkpoint = torch.load(model_path, map_location="cpu")
                    val_auc = checkpoint.get("val_auc", 0.0)
                    logger.info(f"Found BEST model: {model_path} (AUC: {val_auc:.4f})")
                    return model_path, val_auc
                except:
                    pass

    # Otherwise, look for legacy model path
    legacy_path = base_dir / "resnet18_best.pth"
    if legacy_path.exists():
        try:
            checkpoint = torch.load(legacy_path, map_location="cpu")
            val_auc = checkpoint.get("val_auc", 0.0)
            logger.info(f"Found legacy model: {legacy_path} (AUC: {val_auc:.4f})")
            return legacy_path, val_auc
        except:
            pass

    # Finally, search all session folders for best AUC
    best_path, best_auc = None, 0.0
    for session_dir in base_dir.glob("session_*"):
        model_path = session_dir / "resnet18_best.pth"
        if model_path.exists():
            try:
                checkpoint = torch.load(model_path, map_location="cpu")
                val_auc = checkpoint.get("val_auc", 0.0)
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_path = model_path
            except:
                pass

    if best_path:
        logger.info(f"Found best model: {best_path} (AUC: {best_auc:.4f})")

    return best_path, best_auc


def update_best_model_marker(session_dir: Path, base_dir: Path = None):
    """
    Mark this session as the new BEST by renaming folder.
    Also removes -BEST suffix from previous best.
    """

    if base_dir is None:
        base_dir = PROJECT_ROOT / "artifacts" / "models" / "dl"

    # Remove -BEST from any existing folders
    for folder in base_dir.glob("*-BEST"):
        new_name = str(folder).replace("-BEST", "")
        try:
            folder.rename(new_name)
            logger.info(f"Removed BEST marker from: {folder.name}")
        except:
            pass

    # Add -BEST suffix to current session
    if session_dir.exists() and not str(session_dir).endswith("-BEST"):
        new_path = Path(str(session_dir) + "-BEST")
        try:
            session_dir.rename(new_path)
            logger.info(f"Marked as BEST: {new_path.name}")
            return new_path
        except Exception as e:
            logger.warning(f"Could not rename to BEST: {e}")

    return session_dir


class DashboardLogger:
    """Logs training state for the live dashboard."""

    def __init__(self, state_file: Path = DASHBOARD_STATE_FILE):
        self.state_file = state_file
        self.state = {
            "status": "initializing",
            "start_time": datetime.now().isoformat(),
            "current_epoch": 0,
            "total_epochs": 0,
            "current_batch": 0,
            "total_batches": 0,
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_auc": [],
            "learning_rate": [],
            "current_image": None,
            "current_prediction": None,
            "current_label": None,
            "current_confidence": None,
            "current_probs": {},
            "gpu_memory_used": 0,
            "gpu_memory_total": 0,
            "gpu_utilization": 0,
            "best_val_acc": 0,
            "best_val_auc": 0,
            "samples_processed": 0,
            "recent_predictions": [],
            "model_architecture": "",
            "device": "",
            # Extended dashboard state
            "epoch_times": [],
            "hyperparameters": {},
            "precision": [],
            "recall": [],
            "f1": [],
            "class_accuracies": {},
        }
        self.epoch_start_time = None
        self.save()

    def update(self, **kwargs):
        """Update state and save to file."""
        self.state.update(kwargs)

        # Update GPU stats
        if torch.cuda.is_available():
            self.state["gpu_memory_used"] = torch.cuda.memory_allocated() / 1e9
            self.state["gpu_memory_total"] = (
                torch.cuda.get_device_properties(0).total_memory / 1e9
            )
            # Rough utilization estimate based on memory
            self.state["gpu_utilization"] = min(
                100,
                (self.state["gpu_memory_used"] / self.state["gpu_memory_total"])
                * 100
                * 1.5,
            )

        self.save()

    def add_prediction(
        self, image_path: str, prediction: int, label: int, confidence: float
    ):
        """Add a recent prediction for display."""
        pred = {
            "image_path": str(image_path),
            "prediction": "PNEUMONIA" if prediction == 1 else "NORMAL",
            "label": "PNEUMONIA" if label == 1 else "NORMAL",
            "confidence": float(confidence),
            "correct": prediction == label,
            "timestamp": datetime.now().isoformat(),
        }
        self.state["recent_predictions"].append(pred)
        # Keep only last 20 predictions
        self.state["recent_predictions"] = self.state["recent_predictions"][-20:]
        self.save()

    def save(self):
        """Save state to JSON file."""
        try:
            with open(self.state_file, "w") as f:
                json.dump(self.state, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Could not save dashboard state: {e}")

    def start_epoch(self):
        """Mark epoch start for timing."""
        self.epoch_start_time = datetime.now()

    def end_epoch(self):
        """Record epoch duration."""
        if self.epoch_start_time:
            duration = (datetime.now() - self.epoch_start_time).total_seconds()
            self.state["epoch_times"].append(duration)
            self.epoch_start_time = None
            self.save()

    def set_hyperparameters(
        self, batch_size, learning_rate, optimizer, weight_decay, patience
    ):
        """Set hyperparameters for display."""
        self.state["hyperparameters"] = {
            "batch_size": batch_size,
            "learning_rate": f"{learning_rate:.0e}",
            "optimizer": optimizer,
            "weight_decay": f"{weight_decay:.0e}",
            "patience": patience,
        }
        self.save()

    def finish(self, status: str = "completed"):
        """Mark training as finished."""
        self.state["status"] = status
        self.state["end_time"] = datetime.now().isoformat()
        self.save()


def setup_gpu(memory_fraction: float = 0.9):
    """Setup GPU with memory fraction limit."""
    if not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        return torch.device("cpu")

    device = torch.device("cuda")

    # Set memory fraction (PyTorch 1.8+)
    try:
        torch.cuda.set_per_process_memory_fraction(memory_fraction, device=0)
        logger.info(f"GPU memory limited to {memory_fraction * 100:.0f}%")
    except Exception as e:
        logger.warning(f"Could not set memory fraction: {e}")

    # Enable TF32 for faster training on Ampere+ GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    logger.info(
        f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
    )

    return device


def train_one_epoch(
    model, loader, criterion, optimizer, device, dashboard: DashboardLogger, epoch: int
):
    """Train for one epoch with dashboard updates."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    dashboard.update(status="training", current_epoch=epoch + 1)

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1} Training", leave=False)
    for batch_idx, batch in enumerate(pbar):
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            images, labels, paths = batch
        else:
            images, labels = batch
            paths = None
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Update dashboard every 5 batches
        if batch_idx % 5 == 0:
            sample_idx = 0
            dashboard.update(
                current_batch=batch_idx + 1,
                total_batches=len(loader),
                samples_processed=total,
            )

            # Log a sample prediction
            if images.size(0) > 0:
                update_kwargs = {
                    "current_prediction": "PNEUMONIA"
                    if predicted[sample_idx].item() == 1
                    else "NORMAL",
                    "current_label": "PNEUMONIA"
                    if labels[sample_idx].item() == 1
                    else "NORMAL",
                    "current_confidence": float(
                        probs[sample_idx, predicted[sample_idx]].item()
                    ),
                    "current_probs": {
                        "NORMAL": float(probs[sample_idx, 0].item()),
                        "PNEUMONIA": float(probs[sample_idx, 1].item()),
                    },
                }
                if paths:
                    update_kwargs["current_image"] = str(paths[sample_idx])
                dashboard.update(**update_kwargs)

        current_loss = running_loss / total
        current_acc = correct / total
        pbar.set_postfix({"loss": f"{current_loss:.4f}", "acc": f"{current_acc:.4f}"})

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def validate(
    model,
    loader,
    criterion,
    device,
    dashboard: DashboardLogger,
    file_paths: list = None,
):
    """Validate model with dashboard updates."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_probs = []
    all_labels = []

    dashboard.update(status="validating")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Validation", leave=False)):
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                images, labels, paths = batch
            else:
                images, labels = batch
                paths = None
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_probs.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Log predictions to dashboard
            for i in range(min(3, images.size(0))):  # Log up to 3 per batch
                if paths:
                    img_path = paths[i]
                else:
                    img_idx = batch_idx * loader.batch_size + i
                    img_path = (
                        file_paths[img_idx]
                        if file_paths and img_idx < len(file_paths)
                        else f"image_{img_idx}"
                    )
                dashboard.add_prediction(
                    image_path=img_path,
                    prediction=predicted[i].item(),
                    label=labels[i].item(),
                    confidence=float(probs[i, predicted[i]].item()),
                )

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    # Calculate metrics
    all_preds = [1 if p > 0.5 else 0 for p in all_probs]

    try:
        epoch_auc = roc_auc_score(all_labels, all_probs)
    except:
        epoch_auc = 0.5

    # Per-class metrics
    try:
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        cm = confusion_matrix(all_labels, all_preds)

        # Log per-class accuracy
        if len(cm) == 2:
            tn, fp, fn, tp = cm.ravel()
            normal_acc = tn / (tn + fp) if (tn + fp) > 0 else 0
            pneumonia_acc = tp / (tp + fn) if (tp + fn) > 0 else 0
            logger.info(
                f"Per-class Acc: NORMAL={normal_acc:.4f}, PNEUMONIA={pneumonia_acc:.4f}"
            )
            logger.info(f"Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
            logger.info(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    except Exception as e:
        logger.warning(f"Could not compute per-class metrics: {e}")
        precision, recall, f1 = 0, 0, 0

    return epoch_loss, epoch_acc, epoch_auc


def train_deep_learning(
    max_samples: int = None,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    memory_fraction: float = 0.9,
    patience: int = 5,
    dataset: str = "kaggle",
):
    """
    Main deep learning training function with dashboard integration.

    Args:
        max_samples: Limit dataset size (None for full dataset)
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Initial learning rate
        memory_fraction: Fraction of GPU memory to use (0.0-1.0)
        patience: Early stopping patience
    """

    if not check_torch_available():
        logger.error("PyTorch not available!")
        return None

    # Initialize dashboard logger
    dashboard = DashboardLogger()

    try:
        # Setup GPU
        device = setup_gpu(memory_fraction)
        dashboard.update(device=str(device))

        # Set seeds
        set_all_seeds(REPRO_CONFIG.SEED)

        # Load data
        dashboard.update(status="loading_data")
        logger.info(f"Loading dataset: {dataset}")

        # Load dataset based on selection
        if dataset == "combined":
            audit = load_combined_datasets()
        elif dataset == "african":
            from src.data_loading import load_dataset_from_folder

            african_dir = RAW_DATA_DIR / "chest_Xray_african"
            label_map = {"NORMAL": 0, "PNEUMONIA": 1}
            audit = load_dataset_from_folder(
                african_dir, "chest_xray_african", label_map
            )
        else:  # default: kaggle
            data_dir = RAW_DATA_DIR / DATASET_CONFIG.DATASET_A_NAME
            audit = load_chest_xray_kaggle(data_dir)

        images_info = audit.images

        if max_samples and len(images_info) > max_samples:
            logger.info(f"Limiting dataset to {max_samples} samples")
            images_info = images_info[:max_samples]

        logger.info(f"Dataset size: {len(images_info)} images")

        # Split data
        dashboard.update(status="preparing_data")
        train_idx, val_idx, test_idx = split_stratified(
            images_info, test_size=0.1, val_size=0.1
        )

        train_files = [images_info[i].filepath for i in train_idx]
        train_labels = [images_info[i].label for i in train_idx]
        val_files = [images_info[i].filepath for i in val_idx]
        val_labels = [images_info[i].label for i in val_idx]

        logger.info(f"Train: {len(train_files)}, Val: {len(val_files)}")

        # Create transforms
        import torchvision.transforms as T

        train_transform = T.Compose(
            [
                T.Resize(PREPROCESS_CONFIG.IMAGE_SIZE),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(15),  # Increased from 10
                T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                T.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.1
                ),  # Increased
                T.RandomGrayscale(p=0.1),  # Occasional grayscale
                T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),  # Slight blur
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

        val_transform = T.Compose(
            [
                T.Resize(PREPROCESS_CONFIG.IMAGE_SIZE),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

        # Create datasets and loaders
        train_dataset = ChestXRayDataset(
            train_files, train_labels, transform=train_transform, return_paths=True
        )
        val_dataset = ChestXRayDataset(
            val_files, val_labels, transform=val_transform, return_paths=True
        )

        num_workers = 4 if device.type == "cuda" else 0

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True if device.type == "cuda" else False,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True if device.type == "cuda" else False,
        )

        session_dir = create_session_folder()
        save_path = session_dir / "resnet18_best.pth"

        # Setup MLflow
        try:
            from src.utils.reproducibility import setup_mlflow
            import mlflow
            use_mlflow = setup_mlflow("Pneumonia_Detection_DL")
        except ImportError:
            use_mlflow = False
            logger.warning("MLflow not installed/setup")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if use_mlflow:
            mlflow.start_run(run_name=f"resnet18_{timestamp}")
            mlflow.log_params({
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "backbone": "resnet18",
                "seed": REPRO_CONFIG.SEED,
                "dataset": dataset,
                "device": str(device)
            })

        # Initialize model
        dashboard.update(status="initializing_model")
        logger.info("Initializing ResNet18 model...")

        model = PneumoniaResNet(backbone="resnet18", num_classes=2)

        # Try to load from previous best model (transfer learning)
        prev_best_path, prev_best_auc = find_best_model()
        if prev_best_path:
            try:
                checkpoint = torch.load(prev_best_path, map_location=device)
                if "model_state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["model_state_dict"])
                else:
                    model.load_state_dict(checkpoint)
                logger.info(
                    f"Loaded weights from previous best model (AUC: {prev_best_auc:.4f})"
                )
            except Exception as e:
                logger.warning(
                    f"Could not load previous model: {e}. Starting from scratch."
                )
        else:
            logger.info("No previous model found. Starting from scratch.")

        model.to(device)

        # Log model architecture
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        dashboard.update(
            model_architecture=f"ResNet18 - {total_params:,} params ({trainable_params:,} trainable)",
            total_epochs=epochs,
        )

        # Loss and optimizer with Focal Loss to handle severe class imbalance
        weight_decay = 1e-4

        # Calculate class weights: inverse of class frequency
        # NORMAL: 1583 (27%), PNEUMONIA: 4273 (73%)
        # Weight for NORMAL should be higher to balance
        class_counts = [
            sum(1 for l in train_labels if l == 0),
            sum(1 for l in train_labels if l == 1),
        ]
        total_samples = len(train_labels)
        class_weights = torch.tensor(
            [
                total_samples / (2 * class_counts[0]),
                total_samples / (2 * class_counts[1]),
            ],
            dtype=torch.float32,
        ).to(device)

        logger.info(
            f"Class weights: NORMAL={class_weights[0]:.3f}, PNEUMONIA={class_weights[1]:.3f}"
        )
        logger.info("Using Focal Loss (gamma=2.0) for better imbalance handling")

        # Focal Loss: focuses on hard examples, down-weights easy ones
        criterion = FocalLoss(alpha=class_weights, gamma=2.0)
        optimizer = optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=2, factor=0.5
        )
        early_stopping = EarlyStopping(patience=patience, mode="max")

        # Log hyperparameters to dashboard
        dashboard.set_hyperparameters(
            batch_size=batch_size,
            learning_rate=learning_rate,
            optimizer="AdamW",
            weight_decay=weight_decay,
            patience=patience,
        )

        # Training loop
        best_val_acc = 0.0
        best_val_auc = 0.0
        # save_path is already set to session_dir / "resnet18_best.pth" above

        logger.info(f"Starting training for {epochs} epochs...")
        dashboard.update(status="training")

        for epoch in range(epochs):
            logger.info(f"\nEpoch {epoch + 1}/{epochs}")

            # Start epoch timing
            dashboard.start_epoch()

            # Train
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device, dashboard, epoch
            )

            # Validate
            val_loss, val_acc, val_auc = validate(
                model, val_loader, criterion, device, dashboard, val_files
            )

            # End epoch timing
            dashboard.end_epoch()

            # Get current LR
            current_lr = optimizer.param_groups[0]["lr"]

            # Update dashboard with epoch results
            dashboard.state["train_loss"].append(float(train_loss))
            dashboard.state["train_acc"].append(float(train_acc))
            dashboard.state["val_loss"].append(float(val_loss))
            dashboard.state["val_acc"].append(float(val_acc))
            dashboard.state["val_auc"].append(float(val_auc))
            dashboard.state["learning_rate"].append(float(current_lr))

            if val_acc > best_val_acc:
                best_val_acc = val_acc
            if val_auc > best_val_auc:
                best_val_auc = val_auc

            dashboard.update(
                best_val_acc=best_val_acc, best_val_auc=best_val_auc, status="training"
            )

            if use_mlflow:
                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_auc": val_auc,
                    "lr": current_lr
                }, step=epoch)

            logger.info(f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}")
            logger.info(
                f"Val Loss:   {val_loss:.4f} Acc: {val_acc:.4f} AUC: {val_auc:.4f}"
            )
            logger.info(f"LR: {current_lr:.6f}")

            # Learning rate scheduling
            scheduler.step(val_auc)

            # Early stopping check
            if early_stopping(val_auc, model):
                logger.info("Early stopping triggered!")
                dashboard.update(status="early_stopped")
                break

            # Save best model
            if val_auc >= best_val_auc:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_acc": val_acc,
                        "val_auc": val_auc,
                    },
                    save_path,
                )
                logger.info(f"Saved best model to {save_path}")

        dashboard.finish("completed")
        logger.info("\nTraining complete!")
        logger.info(f"Best Val Acc: {best_val_acc:.4f}")
        logger.info(f"Best Val AUC: {best_val_auc:.4f}")
        logger.info(f"Model saved to: {save_path}")

        # Update best model marker if this model is better than previous best
        if best_val_auc > prev_best_auc:
            session_dir = update_best_model_marker(session_dir)
            logger.info(
                f"New best model! (AUC: {best_val_auc:.4f} > {prev_best_auc:.4f})"
            )
        else:
            logger.info(
                f"Previous model is still best (AUC: {prev_best_auc:.4f} > {best_val_auc:.4f})"
            )

        if use_mlflow:
            if best_val_auc > 0:
                mlflow.log_metric("best_val_auc", best_val_auc)
                mlflow.log_artifact(str(save_path))
            mlflow.end_run()

        return save_path

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        dashboard.finish("failed")
        if use_mlflow:
            mlflow.end_run()
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train deep learning model with dashboard"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None, help="Limit dataset size"
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--gpu-memory", type=float, default=0.9, help="GPU memory fraction (0-1)"
    )
    parser.add_argument(
        "--patience", type=int, default=5, help="Early stopping patience"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="kaggle",
        choices=["kaggle", "african", "combined"],
        help="Dataset to use: kaggle, african, or combined",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of training runs (each run creates a new session)",
    )

    args = parser.parse_args()

    for run in range(args.runs):
        if args.runs > 1:
            print(f"\n{'=' * 60}")
            print(f"TRAINING RUN {run + 1}/{args.runs}")
            print(f"{'=' * 60}\n")

        train_deep_learning(
            max_samples=args.max_samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            memory_fraction=args.gpu_memory,
            patience=args.patience,
            dataset=args.dataset,
        )

        if args.runs > 1 and run < args.runs - 1:
            print(f"\nRun {run + 1} complete. Starting next run automatically...")

    if args.runs > 1:
        print(f"\n{'=' * 60}")
        print(f"ALL {args.runs} TRAINING RUNS COMPLETE!")
        print(f"Total epochs: {args.runs * args.epochs}")
        print(f"{'=' * 60}")
