# Complete Workflow Guide

This guide explains how to run the entire pneumonia detection pipeline.

## Quick Start

### Run Everything with Live Dashboard

**Terminal 1 - Start the Dashboard:**

```bash
make dashboard
```

This opens a browser at http://localhost:8501 showing real-time training visualization.

**Terminal 2 - Run Training:**

```bash
make pipeline
```

### Or Run Without Dashboard

```bash
# Full pipeline (classical ML + deep learning)
make pipeline

# Classical ML only (no GPU needed, faster)
make pipeline-classical

# Quick test
make pipeline-quick
```

## Live Training Dashboard

The dashboard shows:

- **Real-time loss and accuracy curves**
- **X-ray scans being processed**
- **Current predictions vs ground truth**
- **GPU memory utilization**
- **ROC-AUC scores**

### Start Dashboard

```bash
make dashboard
# Or directly:
streamlit run scripts/dashboard.py
```

Then open http://localhost:8501 in your browser.

## Command Reference

### Full Pipeline

```bash
# Complete pipeline with defaults (90% GPU, 20 epochs)
./run.sh

# Skip deep learning (CPU only, fast)
./run.sh --skip-dl

# Custom GPU settings
./run.sh --gpu-memory 0.9 --dl-epochs 30 --dl-batch-size 64

# Use full dataset
./run.sh --full-dataset
```

### Deep Learning Only

```bash
# Train with dashboard
make train-dl-dashboard

# Train without dashboard
make train-dl

# Custom settings via environment
GPU_MEMORY=0.9 EPOCHS=30 make train-dl
```

### Classical ML Only

```bash
make train-classical
# Or
python scripts/train_save_best.py
```

## GPU Configuration

The pipeline uses your NVIDIA GPU with these defaults:

- **Memory allocation:** 90% (`--gpu-memory 0.9`)
- **Batch size:** 32 (`--dl-batch-size 32`)
- **Epochs:** 20 (`--dl-epochs 20`)
- **Early stopping:** 5 epochs patience (`--dl-patience 5`)

### Monitor GPU Usage

```bash
# From WSL
nvidia-smi

# Watch continuously
watch -n 1 nvidia-smi
```

## Pipeline Steps

When you run `./run.sh`, it executes:

1. **Setup** - Initialize seeds, logging, check GPU
2. **Data Audit** - Load dataset, show statistics
3. **Preprocessing** - Resize to 224x224, normalize, cache
4. **Split** - 70% train, 10% val, 20% test (stratified)
5. **Classical ML** - 5-fold CV on multiple models
6. **Best Classical** - Train and save best model
7. **Deep Learning** - Train ResNet18 on GPU (if available)
8. **Evaluation** - Generate metrics

## Output Files

```
artifacts/
├── models/
│   ├── classical/
│   │   └── logistic_regression_hog.joblib
│   └── dl/
│       └── resnet18_best.pth
├── metrics/
│   └── classical_ml_comparison.csv
└── figures/

logs/
└── training_state.json    # Dashboard reads this

data/
└── splits/
    └── chest_Xray_stratified_seed42_split.json
```

## Inference

After training, run predictions:

```bash
# Classical model
python scripts/inference.py \
    --image data/test.jpg \
    --model artifacts/models/classical/logistic_regression_hog.joblib \
    --type sklearn

# Deep learning model
python scripts/inference.py \
    --image data/test.jpg \
    --model artifacts/models/dl/resnet18_best.pth \
    --type torch
```

## Troubleshooting

### GPU not detected

```bash
# Check CUDA is available
python -c "import torch; print(torch.cuda.is_available())"

# Check GPU name
nvidia-smi
```

### Out of memory

Reduce batch size or GPU memory allocation:

```bash
./run.sh --dl-batch-size 16 --gpu-memory 0.7
```

### Dashboard not updating

Make sure training is running. The dashboard reads from `logs/training_state.json`.

### Classical ML is slow

Use `--max-samples` to limit dataset:

```bash
./run.sh --max-samples 1000 --skip-dl
```
