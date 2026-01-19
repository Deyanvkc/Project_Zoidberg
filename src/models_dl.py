"""
Deep Learning models for the CAD pneumonia detection pipeline.
Implements transfer learning with pretrained CNNs.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Callable
import numpy as np
import time

from .config import DL_CONFIG, PREPROCESS_CONFIG, REPRO_CONFIG

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_torch_available() -> bool:
    """Check if PyTorch is available."""
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


if check_torch_available():
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms
    from PIL import Image

    class ChestXRayDataset(Dataset):
        """
        PyTorch Dataset for chest X-ray images.
        """

        def __init__(
            self,
            filepaths: List[Path],
            labels: List[int],
            transform: Optional[Callable] = None,
            return_paths: bool = False,
        ):
            """
            Initialize dataset.

            Args:
                filepaths: List of image file paths.
                labels: List of labels.
                transform: Optional transform function.
            """
            self.filepaths = [Path(p) for p in filepaths]
            self.labels = labels
            self.transform = transform
            self.return_paths = return_paths

        def __len__(self) -> int:
            return len(self.filepaths)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
            filepath = self.filepaths[idx]
            label = self.labels[idx]

            # Load image
            img = Image.open(filepath).convert("RGB")

            # Apply transform
            if self.transform is not None:
                img = self.transform(img)

            if self.return_paths:
                return img, label, str(filepath)

            return img, label

    class PneumoniaClassifier(nn.Module):
        """
        CNN classifier for pneumonia detection using transfer learning.
        """

        def __init__(
            self,
            backbone: str = DL_CONFIG.BACKBONE,
            num_classes: int = DL_CONFIG.NUM_CLASSES,
            pretrained: bool = DL_CONFIG.PRETRAINED,
            dropout_rate: float = DL_CONFIG.DROPOUT_RATE,
        ):
            """
            Initialize the classifier.

            Args:
                backbone: Name of the backbone architecture.
                num_classes: Number of output classes.
                pretrained: Whether to use pretrained weights.
                dropout_rate: Dropout rate for regularization.
            """
            super().__init__()

            self.backbone_name = backbone
            self.num_classes = num_classes

            # Load pretrained backbone
            self.backbone, self.feature_dim = self._load_backbone(backbone, pretrained)

            # Classification head
            self.classifier = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(self.feature_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate / 2),
                nn.Linear(256, num_classes),
            )

            logger.info(
                f"Created {backbone} classifier with "
                f"{self.feature_dim} features -> {num_classes} classes"
            )

        def _load_backbone(self, name: str, pretrained: bool) -> Tuple[nn.Module, int]:
            """Load pretrained backbone and get feature dimension."""

            weights = "IMAGENET1K_V1" if pretrained else None

            if name == "resnet18":
                model = models.resnet18(weights=weights)
                feature_dim = model.fc.in_features
                model.fc = nn.Identity()

            elif name == "resnet50":
                model = models.resnet50(weights=weights)
                feature_dim = model.fc.in_features
                model.fc = nn.Identity()

            elif name == "densenet121":
                model = models.densenet121(weights=weights)
                feature_dim = model.classifier.in_features
                model.classifier = nn.Identity()

            elif name == "efficientnet_b0":
                model = models.efficientnet_b0(weights=weights)
                feature_dim = model.classifier[1].in_features
                model.classifier = nn.Identity()

            else:
                raise ValueError(f"Unknown backbone: {name}")

            return model, feature_dim

        def freeze_backbone(self):
            """Freeze all backbone parameters."""
            for param in self.backbone.parameters():
                param.requires_grad = False
            logger.info("Backbone frozen")

        def unfreeze_backbone(self, num_layers: Optional[int] = None):
            """
            Unfreeze backbone parameters.

            Args:
                num_layers: Number of layers to unfreeze from the end.
                           None = unfreeze all.
            """
            params = list(self.backbone.parameters())

            if num_layers is None:
                for param in params:
                    param.requires_grad = True
                logger.info("Entire backbone unfrozen")
            else:
                # Unfreeze last N layers
                for param in params[:-num_layers]:
                    param.requires_grad = False
                for param in params[-num_layers:]:
                    param.requires_grad = True
                logger.info(f"Last {num_layers} backbone layers unfrozen")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Forward pass."""
            features = self.backbone(x)
            return self.classifier(features)

        def get_features(self, x: torch.Tensor) -> torch.Tensor:
            """Extract features without classification."""
            return self.backbone(x)

    class EarlyStopping:
        """Early stopping to stop training when validation metric stops improving."""

        def __init__(
            self,
            patience: int = DL_CONFIG.EARLY_STOPPING_PATIENCE,
            min_delta: float = 0.0,
            mode: str = "max",
        ):
            """
            Initialize early stopping.

            Args:
                patience: Number of epochs to wait for improvement.
                min_delta: Minimum change to qualify as an improvement.
                mode: 'max' or 'min' depending on the metric.
            """
            self.patience = patience
            self.min_delta = min_delta
            self.mode = mode
            self.counter = 0
            self.best_score = None
            self.early_stop = False
            self.best_model_state = None

        def __call__(self, score: float, model: nn.Module) -> bool:
            """
            Check if training should stop.

            Args:
                score: Current validation score.
                model: Model to save state from.

            Returns:
                True if training should stop.
            """
            if self.best_score is None:
                self.best_score = score
                self.best_model_state = model.state_dict().copy()
                return False

            if self.mode == "max":
                improved = score > self.best_score + self.min_delta
            else:
                improved = score < self.best_score - self.min_delta

            if improved:
                self.best_score = score
                self.best_model_state = model.state_dict().copy()
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True

            return self.early_stop

        def restore_best_model(self, model: nn.Module):
            """Restore model to best state."""
            if self.best_model_state is not None:
                model.load_state_dict(self.best_model_state)
                logger.info("Restored best model state")

    class DeepLearningTrainer:
        """
        Trainer for deep learning models.
        """

        def __init__(
            self,
            model: nn.Module,
            device: str = "auto",
            learning_rate: float = DL_CONFIG.LEARNING_RATE,
            weight_decay: float = DL_CONFIG.WEIGHT_DECAY,
            use_amp: bool = DL_CONFIG.USE_AMP,
        ):
            """
            Initialize trainer.

            Args:
                model: Model to train.
                device: Device to use ('auto', 'cuda', 'cpu', 'mps').
                learning_rate: Learning rate.
                weight_decay: Weight decay for regularization.
                use_amp: Whether to use automatic mixed precision.
            """
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                elif (
                    hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                ):
                    device = "mps"
                else:
                    device = "cpu"

            self.device = torch.device(device)
            self.model = model.to(self.device)
            self.learning_rate = learning_rate
            self.weight_decay = weight_decay
            self.use_amp = use_amp and device == "cuda"

            # Scaler for mixed precision
            self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

            # Training history
            self.history = {
                "train_loss": [],
                "val_loss": [],
                "train_auc": [],
                "val_auc": [],
                "learning_rates": [],
            }

            logger.info(f"Trainer initialized on {self.device}")

        def _create_optimizer(self) -> optim.Optimizer:
            """Create optimizer."""
            return optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

        def _create_scheduler(
            self,
            optimizer: optim.Optimizer,
            scheduler_type: str = DL_CONFIG.LR_SCHEDULER,
        ) -> Any:
            """Create learning rate scheduler."""
            if scheduler_type == "step":
                return optim.lr_scheduler.StepLR(
                    optimizer,
                    step_size=DL_CONFIG.LR_STEP_SIZE,
                    gamma=DL_CONFIG.LR_GAMMA,
                )
            elif scheduler_type == "cosine":
                return optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=DL_CONFIG.EPOCHS
                )
            elif scheduler_type == "reduce_on_plateau":
                return optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="max",
                    factor=DL_CONFIG.LR_FACTOR,
                    patience=DL_CONFIG.LR_PATIENCE,
                )
            else:
                return None

        def train_epoch(
            self,
            train_loader: DataLoader,
            optimizer: optim.Optimizer,
            criterion: nn.Module,
        ) -> Tuple[float, float]:
            """
            Train for one epoch.

            Returns:
                Tuple of (average loss, AUC).
            """
            from sklearn.metrics import roc_auc_score

            self.model.train()
            total_loss = 0.0
            all_preds = []
            all_labels = []

            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()

                # Forward pass with optional AMP
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = criterion(outputs, labels)

                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), DL_CONFIG.GRAD_CLIP_NORM
                    )
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), DL_CONFIG.GRAD_CLIP_NORM
                    )
                    optimizer.step()

                total_loss += loss.item()

                # Store predictions
                probs = torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy()
                all_preds.extend(probs)
                all_labels.extend(labels.cpu().numpy())

            avg_loss = total_loss / len(train_loader)

            # Calculate AUC
            try:
                auc = roc_auc_score(all_labels, all_preds)
            except:
                auc = 0.5

            return avg_loss, auc

        @torch.no_grad()
        def evaluate(
            self, data_loader: DataLoader, criterion: nn.Module
        ) -> Tuple[float, float, np.ndarray, np.ndarray]:
            """
            Evaluate model on data.

            Returns:
                Tuple of (average loss, AUC, predictions, labels).
            """
            from sklearn.metrics import roc_auc_score

            self.model.eval()
            total_loss = 0.0
            all_preds = []
            all_labels = []

            for images, labels in data_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                total_loss += loss.item()

                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                all_preds.extend(probs)
                all_labels.extend(labels.cpu().numpy())

            avg_loss = total_loss / len(data_loader)

            all_preds = np.array(all_preds)
            all_labels = np.array(all_labels)

            try:
                auc = roc_auc_score(all_labels, all_preds)
            except:
                auc = 0.5

            return avg_loss, auc, all_preds, all_labels

        def train(
            self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            epochs: int = DL_CONFIG.EPOCHS,
            class_weights: Optional[np.ndarray] = None,
            early_stopping_patience: int = DL_CONFIG.EARLY_STOPPING_PATIENCE,
        ) -> Dict[str, List]:
            """
            Full training loop.

            Args:
                train_loader: Training data loader.
                val_loader: Validation data loader.
                epochs: Number of epochs.
                class_weights: Optional class weights for imbalanced data.
                early_stopping_patience: Patience for early stopping.

            Returns:
                Training history.
            """
            # Setup
            optimizer = self._create_optimizer()
            scheduler = self._create_scheduler(optimizer)

            # Loss function
            if class_weights is not None:
                weights = torch.tensor(class_weights, dtype=torch.float32).to(
                    self.device
                )
                criterion = nn.CrossEntropyLoss(weight=weights)
            else:
                criterion = nn.CrossEntropyLoss()

            # Early stopping
            early_stopping = EarlyStopping(patience=early_stopping_patience, mode="max")

            start_time = time.time()

            for epoch in range(epochs):
                # Train
                train_loss, train_auc = self.train_epoch(
                    train_loader, optimizer, criterion
                )

                # Validate
                val_loss, val_auc, _, _ = self.evaluate(val_loader, criterion)

                # Update scheduler
                current_lr = optimizer.param_groups[0]["lr"]
                if scheduler is not None:
                    if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(val_auc)
                    else:
                        scheduler.step()

                # Store history
                self.history["train_loss"].append(train_loss)
                self.history["val_loss"].append(val_loss)
                self.history["train_auc"].append(train_auc)
                self.history["val_auc"].append(val_auc)
                self.history["learning_rates"].append(current_lr)

                logger.info(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f} - "
                    f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f} - "
                    f"LR: {current_lr:.2e}"
                )

                # Early stopping
                if early_stopping(val_auc, self.model):
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    early_stopping.restore_best_model(self.model)
                    break

            training_time = time.time() - start_time
            logger.info(f"Training completed in {training_time:.1f}s")
            self.history["training_time"] = training_time

            return self.history

        def train_two_phase(
            self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            phase1_epochs: int = DL_CONFIG.PHASE1_EPOCHS,
            phase2_epochs: int = DL_CONFIG.PHASE2_EPOCHS,
            unfreeze_layers: int = DL_CONFIG.UNFREEZE_LAYERS,
            class_weights: Optional[np.ndarray] = None,
        ) -> Dict[str, List]:
            """
            Two-phase training: frozen backbone, then fine-tuning.

            Args:
                train_loader: Training data loader.
                val_loader: Validation data loader.
                phase1_epochs: Epochs for phase 1 (frozen backbone).
                phase2_epochs: Epochs for phase 2 (fine-tuning).
                unfreeze_layers: Number of layers to unfreeze in phase 2.
                class_weights: Optional class weights.

            Returns:
                Combined training history.
            """
            logger.info("=" * 50)
            logger.info("PHASE 1: Training with frozen backbone")
            logger.info("=" * 50)

            # Freeze backbone
            self.model.freeze_backbone()

            # Train phase 1
            _ = self.train(
                train_loader,
                val_loader,
                epochs=phase1_epochs,
                class_weights=class_weights,
                early_stopping_patience=5,
            )

            logger.info("=" * 50)
            logger.info("PHASE 2: Fine-tuning")
            logger.info("=" * 50)

            # Unfreeze backbone layers
            self.model.unfreeze_backbone(unfreeze_layers)

            # Lower learning rate for fine-tuning
            self.learning_rate = self.learning_rate / 10

            # Reset history for phase 2
            phase1_history = self.history.copy()
            self.history = {
                "train_loss": [],
                "val_loss": [],
                "train_auc": [],
                "val_auc": [],
                "learning_rates": [],
            }

            # Train phase 2
            _ = self.train(
                train_loader,
                val_loader,
                epochs=phase2_epochs,
                class_weights=class_weights,
                early_stopping_patience=DL_CONFIG.EARLY_STOPPING_PATIENCE,
            )

            # Combine histories
            combined_history = {
                "phase1": phase1_history,
                "phase2": self.history,
                "total_epochs": len(phase1_history["train_loss"])
                + len(self.history["train_loss"]),
            }

            return combined_history

        @torch.no_grad()
        def predict(self, data_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
            """
            Get predictions for data.

            Returns:
                Tuple of (probabilities, predicted labels).
            """
            self.model.eval()
            all_probs = []

            for images, _ in data_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                all_probs.extend(probs)

            all_probs = np.array(all_probs)
            predictions = np.argmax(all_probs, axis=1)

            return all_probs, predictions

        def save_model(self, filepath: Path):
            """Save model checkpoint."""
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)

            checkpoint = {
                "model_state_dict": self.model.state_dict(),
                "backbone": self.model.backbone_name,
                "num_classes": self.model.num_classes,
                "history": self.history,
            }

            torch.save(checkpoint, filepath)
            logger.info(f"Model saved to {filepath}")

        def load_model(self, filepath: Path):
            """Load model checkpoint."""
            checkpoint = torch.load(filepath, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.history = checkpoint.get("history", self.history)
            logger.info(f"Model loaded from {filepath}")


def get_data_transforms(
    image_size: Tuple[int, int] = PREPROCESS_CONFIG.IMAGE_SIZE, train: bool = True
) -> transforms.Compose:
    """
    Get data transforms for training or evaluation.

    Args:
        image_size: Target image size.
        train: Whether these are training transforms.

    Returns:
        Composed transforms.
    """
    if not check_torch_available():
        raise ImportError("PyTorch required for this function")

    normalize = transforms.Normalize(
        mean=list(PREPROCESS_CONFIG.IMAGENET_MEAN),
        std=list(PREPROCESS_CONFIG.IMAGENET_STD),
    )

    if train:
        return transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.RandomRotation(PREPROCESS_CONFIG.ROTATION_RANGE),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(
                        PREPROCESS_CONFIG.WIDTH_SHIFT_RANGE,
                        PREPROCESS_CONFIG.HEIGHT_SHIFT_RANGE,
                    ),
                ),
                transforms.RandomHorizontalFlip()
                if PREPROCESS_CONFIG.HORIZONTAL_FLIP
                else transforms.Lambda(lambda x: x),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        return transforms.Compose(
            [transforms.Resize(image_size), transforms.ToTensor(), normalize]
        )


def create_data_loaders(
    train_files: List[Path],
    train_labels: List[int],
    val_files: List[Path],
    val_labels: List[int],
    batch_size: int = DL_CONFIG.BATCH_SIZE,
    num_workers: int = REPRO_CONFIG.NUM_WORKERS,
    image_size: Tuple[int, int] = PREPROCESS_CONFIG.IMAGE_SIZE,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.

    Args:
        train_files: Training image paths.
        train_labels: Training labels.
        val_files: Validation image paths.
        val_labels: Validation labels.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        image_size: Target image size.

    Returns:
        Tuple of (train_loader, val_loader).
    """
    if not check_torch_available():
        raise ImportError("PyTorch required for this function")

    from .utils_repro import get_worker_init_fn

    train_transform = get_data_transforms(image_size, train=True)
    val_transform = get_data_transforms(image_size, train=False)

    train_dataset = ChestXRayDataset(train_files, train_labels, train_transform)
    val_dataset = ChestXRayDataset(val_files, val_labels, val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=REPRO_CONFIG.PIN_MEMORY,
        worker_init_fn=get_worker_init_fn(REPRO_CONFIG.SEED),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=REPRO_CONFIG.PIN_MEMORY,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    print("Deep Learning models module")

    if check_torch_available():
        print("PyTorch available")

        # Create model
        model = PneumoniaClassifier(backbone="resnet18", num_classes=2)
        print(f"Model created: {model.backbone_name}")

        # Test forward pass
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        print(f"Output shape: {output.shape}")
    else:
        print("PyTorch not available")
