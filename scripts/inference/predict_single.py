#!/usr/bin/env python3
"""
Inference script for Pneumonia Detection.
Usage:
    python inference.py --image path/to/image.jpg --model path/to/model.pkl --type sklearn
    python inference.py --image path/to/image.jpg --model path/to/model.pth --type torch
"""

import argparse
import sys
from pathlib import Path
import cv2

# Add src to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import ImagePreprocessor
from src.utils_repro import load_model_artifact


from src.models.explainability import CamExplainer


def predict_single_image(image_path, model_path, model_type="sklearn", explain=False):
    """
    Load an image, preprocess it, and predict using the loaded model.
    """
    print(f"Loading image from: {image_path}")

    # 1. Preprocess
    preprocessor = ImagePreprocessor(target_size=(224, 224))

    # Load raw image directly for visualization
    original_img = cv2.imread(str(image_path))
    if original_img is None:
        raise ValueError(f"Could not load image: {image_path}")
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    # Preprocess for model
    # Sklearn models used minmax normalization (default)
    # Torch models used ImageNet normalization
    normalize_mode = "imagenet" if model_type == "torch" else "minmax"

    # Use __call__ directly as preprocess_single does not exist
    processed_img = preprocessor(image_path, normalize_mode=normalize_mode)

    # 2. Load Model & Predict
    print(f"Loading {model_type} model from: {model_path}")

    if model_type == "sklearn":
        model = load_model_artifact(model_path, model_type="sklearn")

        # Add batch dimension
        batch_images = [processed_img]

        # Predict
        prediction = model.predict(batch_images)[0]
        proba = model.predict_proba(batch_images)[0]

        pred_label = "PNEUMONIA" if prediction == 1 else "NORMAL"
        confidence = proba[1] if prediction == 1 else proba[0]

    elif model_type == "torch":
        import torch
        from src.models_dl import PneumoniaClassifier

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # tailored for our specific DL model class
        model = load_model_artifact(
            model_path,
            model_type="torch",
            model_class=lambda: PneumoniaClassifier(),  # Default config
        )
        model.to(device)
        model.eval()

        # Prepare tensor
        # (H, W, C) -> (C, H, W) -> (1, C, H, W)
        img_tensor = torch.from_numpy(processed_img).permute(2, 0, 1).float()
        img_tensor = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probs, dim=1).item()
            confidence = probs[0][prediction].item()

        pred_label = "PNEUMONIA" if prediction == 1 else "NORMAL"

        if explain:
            print("Generating Grad-CAM heatmap...")
            try:
                explainer = CamExplainer(model)
                heatmap = explainer.explain(img_tensor, target_class=prediction)
                
                # Save heatmap
                output_path = Path(image_path).with_name(f"heatmap_{Path(image_path).name}")
                # heatmap is RGB float [0,1], convert to BGR uint8 for cv2
                heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
                heatmap_uint8 = (heatmap_bgr * 255).astype("uint8")
                cv2.imwrite(str(output_path), heatmap_uint8)
                print(f"Heatmap saved to: {output_path}")
            except Exception as e:
                print(f"Warning: Could not generate heatmap: {e}")

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    print(f"\n{'=' * 30}")
    print(f"Prediction: {pred_label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"{'=' * 30}\n")

    return pred_label, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a single image.")
    parser.add_argument(
        "--image", type=str, required=True, help="Path to input x-ray image"
    )
    parser.add_argument(
        "--model", type=str, required=True, help="Path to trained model file"
    )
    parser.add_argument(
        "--type",
        type=str,
        default="sklearn",
        choices=["sklearn", "torch"],
        help="Model type",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Generate Grad-CAM heatmap (only for torch models)",
    )

    args = parser.parse_args()

    try:
        # returns label, confidence
        predict_single_image(args.image, args.model, args.type, args.explain)
    except Exception as e:
        print(f"Error: {e}")
