#!/usr/bin/env python3
"""
ZOIDBERG 2.0 - Pneumonia Detection web demo (Gradio).

Upload a chest X-ray and get an instant NORMAL / PNEUMONIA prediction from the
classical SVM model trained by `scripts/training/train_classical.py`.

The feature extraction is imported from `src.features.classical`, the exact same
code used at training time, so train and inference can never drift apart.

Usage:
    .venv/bin/python3 scripts/viz/gradio_app.py
    # then open http://localhost:7860
"""

import sys
from pathlib import Path

import cv2
import gradio as gr
import joblib
import numpy as np

# Add project root to path so `src` imports work when run as a script.
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import DATASET_CONFIG, MODELS_DIR, RAW_DATA_DIR  # noqa: E402
from src.features.classical import extract_features  # noqa: E402

BUNDLE_PATH = MODELS_DIR / "classical" / "svm_best.joblib"


def load_bundle(path: Path):
    """Load the model bundle saved by the training script."""
    if not path.exists():
        raise SystemExit(
            f"Model not found at {path}.\n"
            "Train it first:  .venv/bin/python3 scripts/training/train_classical.py"
        )
    bundle = joblib.load(path)
    return bundle["model"], bundle["scaler"], bundle["pca"], bundle["threshold"]


print("Loading SVM model bundle...")
model, scaler, pca, threshold = load_bundle(BUNDLE_PATH)
print(f"Model loaded. Decision threshold: {threshold:.4f}")


def predict(image):
    """Preprocess an uploaded image and return a diagnosis + probabilities."""
    if image is None:
        return "⚠️ Please upload an image.", None

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image

    features = extract_features(gray).reshape(1, -1)
    pca_features = pca.transform(scaler.transform(features))

    prob_normal, prob_pneumonia = model.predict_proba(pca_features)[0]
    prediction = 1 if prob_pneumonia >= threshold else 0

    label = "PNEUMONIA 🔴" if prediction == 1 else "NORMAL 🟢"
    confidence = max(prob_normal, prob_pneumonia) * 100

    result_text = f"""
## Diagnosis: {label}

| Class | Probability |
|-------|------------|
| Normal | {prob_normal:.1%} |
| Pneumonia | {prob_pneumonia:.1%} |

**Confidence: {confidence:.1f}%**

*Decision threshold: {threshold:.4f}*
"""
    confidences = {"Normal": float(prob_normal), "Pneumonia": float(prob_pneumonia)}
    return result_text, confidences


def build_demo():
    """Build the Gradio Blocks interface."""
    with gr.Blocks(
        title="ZOIDBERG 2.0 - Pneumonia Detection",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            """
        # 🫁 ZOIDBERG 2.0 - Pneumonia Detection
        ### Computer Aided Diagnosis from Chest X-Ray Images

        Upload a chest X-ray image to get an instant prediction.
        The model uses **SVM (RBF, class_weight=balanced) + CLAHE + multi-scale HOG + LBP + PCA**.

        *⚠️ This is an ML demo, not a medical device.*
        """
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="Upload Chest X-Ray", type="numpy", height=400)
                predict_btn = gr.Button("🔍 Analyze X-Ray", variant="primary", size="lg")
            with gr.Column(scale=1):
                output_text = gr.Markdown(label="Diagnosis")
                output_label = gr.Label(label="Probability Distribution", num_top_classes=2)

        # Populate examples from the test set if it is available locally.
        example_dir = RAW_DATA_DIR / DATASET_CONFIG.DATASET_A_NAME / "test"
        examples = []
        for cls in ("NORMAL", "PNEUMONIA"):
            cls_dir = example_dir / cls
            if cls_dir.exists():
                examples += [str(p) for p in sorted(cls_dir.iterdir())[:3]]
        if examples:
            gr.Examples(examples=examples, inputs=input_image, label="Example X-Rays")

        predict_btn.click(fn=predict, inputs=input_image, outputs=[output_text, output_label])
        input_image.change(fn=predict, inputs=input_image, outputs=[output_text, output_label])

    return demo


if __name__ == "__main__":
    build_demo().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
    )
