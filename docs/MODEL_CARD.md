# Model Card: Pneumonia Detection Pipeline

## Model Details

- **Developers**: Epitech Data Science Team (T-DEV-810)
- **Model Date**: 2026
- **Model Version**: 1.0
- **Model Type**: Hybrid Ensemble (Classical ML + Deep Learning)
  - **Classical Path**: Logistic Regression with HOG (unstructured) and LBP (texture) features.
  - **Deep Learning Path**: ResNet18 (CNN) pretrained on ImageNet, fine-tuned on X-Ray data.
- **License**: MIT

## Intended Use

- **Primary Use Case**: Computer-Aided Diagnosis (CAD) tool to assist radiologists in screening Chest X-Ray images for signs of pneumonia.
- **Intended Users**: Medical professionals, Radiologists.
- **Out of Scope**:
  - Autonomous diagnosis without human supervision.
  - Use on non-chest X-ray images (e.g., CT scans, fractures).
  - Pediatric use cases (unless specifically validated).

## Factors & Limitations

- **Hardware**: Deep learning models require GPU acceleration for efficient training. Classical models run efficiently on CPU.
- **Image Quality**: Performance degrades on low-resolution, overexposed, or rotated images.
- **Environment**: The model assumes standard posterior-anterior (PA) or anterior-posterior (AP) views.

## Metrics

The primary metric for evaluation is **ROC-AUC** (Receiver Operating Characteristic - Area Under Curve).

- **Sensitivity (Recall)**: Critical for medical screening to minimize False Negatives (missed pneumonia).
- **Specificity**: Important to reduce False Positives (unnecessary stress/tests).

## Training Data

- **Source**: [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
- **Composition**:
  - **Normal**: Clear lung fields.
  - **Pneumonia**: Areas of opacity ( Bacterial or Viral).
- **Preprocessing**:
  - Resizing to 224x224 pixels.
  - Normalization (ImageNet statistics for DL, MinMax for Classical).
  - Data Augmentation: Random rotations (+/- 15deg), Zoom (10%), Horizontal Flips.

## Evaluation Results

- **Classical Baseline (Logistic Regression + HOG)**:
  - Fast training (< 5 mins).
  - Interpretable features (Edge gradients).
  - Performance: ~85-88% AUC (Estimated).

- **Deep Learning (ResNet18)**:
  - SOTA performance.
  - Learned features from raw pixels.
  - Performance: >95% AUC (Expected with full training).

## Ethical Considerations

- **Bias**: The training data is sourced from a specific population (Guangzhou Women and Children’s Medical Center). It may not generalize perfectly to adult populations or diverse demographics without further calibration.
- **Automation Bias**: Users should be warned not to over-rely on the model's output. It is a **support tool**, not a decision maker.
- **False Negatives**: The risk of missing a positive case is non-zero. The threshold is tuned for high sensitivity (0.90 target), which may increase false alarms.

## Recommendations

1.  **Human-in-the-Loop**: Always verified by a Board-Certified Radiologist.
2.  **Continuous Monitoring**: Drift detection should be implemented if deployed in a new hospital setting to watch for changes in X-ray machine distribution or patient demographics.
