# Pneumonia Detection CAD Pipeline

A reproducible Computer-Aided Diagnosis (CAD) pipeline for detecting pneumonia from Chest X-Ray images. This project implements both classical Machine Learning baselines and modern Deep Learning approaches to maximize generalization and performance.

## 🚀 Project Overview

This pipeline is designed to:

1.  **Process** raw X-ray images (resize, normalize, augment).
2.  **Extract Features** using traditional computer vision techniques (HOG, LBP, Raw Pixels).
3.  **Train Models** ranging from simple linear classifiers to deep CNNs with Transfer Learning.
4.  **Evaluate** performance using robust metrics (ROC-AUC, Precision/Recall) and stratified cross-validation.
5.  **Reproducibility**: Fixed seeds, saved artifacts, deterministic behavior

## 🏋️ Training Models

### Complete Pipeline (All-in-One)

Run everything from start to finish:

```bash
# Full pipeline (classical ML + deep learning)
./run.sh

# Classical ML only (faster, no GPU needed)
./run.sh --skip-dl

# Limited dataset size (for testing or WSL memory constraints)
./run.sh --max-samples 1500
```

### Individual Training Scripts

#### Classical Models (CPU)

To train only the best classical baseline (Logistic Regression + HOG):

```bash
.venv/bin/python3 scripts/train_save_best.py
```

#### Deep Learning Models (GPU)

To train the ResNet18 model using your GPU:

```bash
.venv/bin/python3 scripts/train_with_dashboard.py
```

- This uses PyTorch and CUDA.
- Training runs for 20 epochs by default (or until early stopping).
- Saves the best model to `models/dl/resnet18_best.pth`.

### Dataset Strategy

- **Dataset A (Kaggle Chest X-Ray)**: Tuning / model selection (CV + hyperparameter search)

## 📁 Repository Structure

```
├── data/                   # Dataset storage
│   ├── raw/                # Original downloads (Kaggle Chest X-Ray)
│   └── processed/          # Preprocessed tensors and caches
├── notebooks/              # Interactive experiments
│   └── main_pipeline.ipynb # End-to-end analysis and training notebook
├── src/                    # Source code modules
│   ├── config.py           # Central configuration (paths, params)
│   ├── data_loading.py     # Dataset loaders handling structure & splits
│   ├── preprocess.py       # Image resizing, normalization, augmentation
│   ├── features.py         # Feature extractors (HOG, LBP, PCA)
│   ├── models_classical.py # Sklearn pipelines (Logistic Regression, SVM, RF)
│   ├── models_dl.py        # PyTorch CNNs (ResNet, VGG, DenseNet)
│   ├── train.py            # Training loops, cross-validation logic
│   └── evaluate.py         # Metric calculations and plotting
├── logs/                   # Experiment logs
├── reports/                # Generated figures and reports
└── requirements.txt        # Python dependencies
```

## 🧠 How It Works

### 1. Data Pipeline

- **Loading**: The `ChestXRayDataset` class handles loading images from directory structures.
- **Preprocessing** (`src/preprocess.py`): Images are resized (default 224x224), normalized to [0, 1] or ImageNet statistics, and optionally converted to grayscale.
- **Augmentation**: During training, data augmentation (rotation, zoom, flip) is applied to prevent overfitting.

### 2. Classical Machine Learning

Implemented in `src/models_classical.py`.

- **Features**: We extract handcrafted features:
  - **HOG**: Histogram of Oriented Gradients (captures shape/edges).
  - **LBP**: Local Binary Patterns (captures texture).
  - **Raw Pixels**: Flattened image vectors (baseline).
- **Classifiers**: These features are fed into standard classifiers:
  - **Majority Classifier**: Baseline to check class imbalance impact.
  - **Logistic Regression**: Linear baseline.
  - **SVM**: Support Vector Machine for non-linear boundaries.
  - **Random Forest**: Ensemble method for robustness.

### 3. Deep Learning

Implemented in `src/models_dl.py`.

- **Architecture**: Uses **Transfer Learning** with pretrained backbones (e.g., ResNet18, VGG16) from `torchvision`.
- **Fine-Tuning**: The pipeline supports freezing the backbone and training only the head, or unfreezing specific layers for fine-tuning.
- **Training**: Includes **Early Stopping**, Learning Rate Scheduling, and best-model checkpointing.

## 🛠️ Setup & Usage

### Prerequisites

- Python 3.8+
- PyTorch (CUDA recommended for DL)
- Scikit-Learn, Scikit-Image, Pandas, NumPy

### Installation

```bash
pip install -r requirements.txt
# Ensure scikit-image is installed
pip install scikit-image
```

### Quick Start

```bash
# Run complete pipeline (recommended)
make pipeline

# Or use the shell script
./run.sh

# Or directly with Python
python scripts/run_pipeline.py
```

### Running the Pipeline

#### Option 1: Complete Pipeline Script (Recommended)

Run the entire workflow without opening Jupyter:

```bash
# Using the wrapper script (automatically detects virtual environment)
./run.sh

# Or directly with Python
python run_pipeline.py

# With options:
python scripts/run_pipeline.py --skip-dl              # Skip deep learning (classical ML only)
python scripts/run_pipeline.py --max-samples 2000     # Limit dataset size
python scripts/run_pipeline.py --quick                # Quick test run
```

The pipeline script (`run_pipeline.py`) executes all steps:

1. **Setup & Configuration**: Sets seeds, initializes logging
2. **Data Audit**: Loads and analyzes the dataset
3. **Preprocessing**: Resizes, normalizes, and caches images
4. **Train/Val/Test Split**: Creates stratified splits
5. **Classical ML Models**: Runs cross-validation comparison
6. **Train Best Model**: Trains and saves the best classical model
7. **Deep Learning** (optional): Can be skipped with `--skip-dl`
8. **Evaluation**: Generates metrics and reports

#### Option 2: Jupyter Notebook (Interactive)

For interactive exploration and visualization:

1.  Start Jupyter:
    ```bash
    jupyter notebook notebooks/main_pipeline.ipynb
    ```
2.  Run the cells sequentially to:
    - Audit the data.
    - Preprocess and cache images.
    - Run classical baselines.
    - Train deep learning models.
    - Evaluate results.

### Using the Model (Inference)

To run predictions on new images using a trained model, use the `inference.py` script:

```bash
# For a Classical ML model (e.g., Logistic Regression)
.venv/bin/python3 scripts/inference.py --image path/to/xray.jpg --model models/classical/logistic_regression.joblib --type sklearn

# For a Deep Learning model (e.g., ResNet)
.venv/bin/python3 scripts/inference.py --image path/to/xray.jpg --model models/dl/resnet18_best.pth --type torch
```

### Batch Inference (Directory)

To run predictions on an entire folder of images:

```bash
.venv/bin/python3 scripts/batch_inference.py --input_dir data/raw --model models/classical/logistic_regression.joblib --output results.csv
```

> **Note:** Ensure you are using the python executable from your virtual environment (`.venv/bin/python3`) or have activated it (`source .venv/bin/activate`) so that dependencies like `numpy` and `pandas` are found.

## 📊 Evaluation

The evaluation module (`src/evaluate.py`) produces:

- **ROC Curves**: to visualize trade-offs between True Positive and False Positive rates.
- **Confusion Matrices**: to see classification errors.
- **Metrics Table**: AUC, Accuracy, Precision, Recall, F1-Score.

Results are saved to:

- `artifacts/metrics/` - CSV files with evaluation metrics
- `artifacts/figures/` - Visualization plots (ROC curves, confusion matrices)
- `artifacts/models/` - Trained model files

## 🔄 Workflow Summary

The complete pipeline (`run_pipeline.py`) executes these steps automatically:

1. **Setup**: Initializes seeds, logging, and configuration
2. **Data Audit**: Loads dataset and displays statistics
3. **Preprocessing**: Resizes images to 224x224 and caches them
4. **Splitting**: Creates stratified train/val/test splits (70/10/20)
5. **Classical ML**: Runs cross-validation on multiple models (Logistic Regression, SVM, Random Forest)
6. **Best Model**: Trains and saves the best performing classical model
7. **Deep Learning** (optional): Can be run separately with `train_dl_gpu.py`
8. **Evaluation**: Generates metrics and saves results

All artifacts (models, metrics, splits) are saved for reproducibility.

---

**Author**: ML Engineering Team
**Version**: 1.0 (2026)
