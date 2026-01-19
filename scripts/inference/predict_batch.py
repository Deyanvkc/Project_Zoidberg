#!/usr/bin/env python3
"""
Batch Inference Script
Runs prediction on all images in a specified directory.

Usage:
    python3 batch_inference.py --input_dir data/raw --model models/model.pkl --type sklearn
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Add src to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import ImagePreprocessor
from src.utils.reproducibility import load_model_artifact

# Suppress lighter warnings
import warnings

warnings.filterwarnings("ignore")


def run_batch_inference(input_dir, model_path, model_type="sklearn", output_csv=None):
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"Error: Input directory {input_dir} not found.")
        return

    # Find all images
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    image_files = []
    for ext in extensions:
        image_files.extend(list(input_path.glob(f"**/{ext}")))

    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_files)} images. Loading model...")

    # Initialize preprocessor
    preprocessor = ImagePreprocessor(target_size=(224, 224))

    try:
        if model_type == "sklearn":
            model = load_model_artifact(model_path, model_type="sklearn")
        elif model_type == "torch":
            import torch
            from src.models_dl import PneumoniaClassifier

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=device)

            # Create model
            model = PneumoniaClassifier()

            # Handle different checkpoint formats
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                # Checkpoint format with metadata
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                # Direct state_dict format
                model.load_state_dict(checkpoint)

            model.to(device)
            model.eval()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    except Exception as e:
        print(f"Failed to load model from {model_path}: {e}")
        return

    results = []

    print("\nRunning Inference:")
    print(f"{'Filename':<40} | {'Prediction':<15} | {'Confidence':<10}")
    print("-" * 75)

    # Determine normalization mode
    # Sklearn uses minmax (default), Torch uses imagenet
    normalize_mode = "imagenet" if model_type == "torch" else "minmax"

    for img_path in tqdm(image_files, desc="Processing"):
        try:
            # Preprocess
            processed_img = preprocessor(img_path, normalize_mode=normalize_mode)

            # Predict
            if model_type == "sklearn":
                # Add batch dim
                prediction = model.predict([processed_img])[0]
                proba = model.predict_proba([processed_img])[0]
                pred_label = "PNEUMONIA" if prediction == 1 else "NORMAL"
                confidence = proba[1] if prediction == 1 else proba[0]

            elif model_type == "torch":
                # Convert to tensor: (H, W, C) -> (C, H, W) -> (1, C, H, W)
                img_tensor = torch.from_numpy(processed_img).permute(2, 0, 1).float()
                img_tensor = img_tensor.unsqueeze(0).to(device)

                with torch.no_grad():
                    logits = model(img_tensor)
                    probs = torch.softmax(logits, dim=1)
                    prediction = torch.argmax(probs, dim=1).item()
                    confidence = probs[0][prediction].item()
                pred_label = "PNEUMONIA" if prediction == 1 else "NORMAL"

            # Print to console
            print(f"{img_path.name:<40} | {pred_label:<15} | {confidence:.2%}")

            results.append(
                {
                    "filepath": str(img_path),
                    "filename": img_path.name,
                    "prediction": pred_label,
                    "confidence": confidence,
                }
            )

        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")

    # Summary
    if results:
        df = pd.DataFrame(results)
        print("\n" + "=" * 30)
        print("Summary:")
        print(df["prediction"].value_counts())

        if output_csv:
            df.to_csv(output_csv, index=False)
            print(f"\nDetailed results saved to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run batch inference on a folder of images."
    )
    parser.add_argument(
        "--input_dir", type=str, required=True, help="Directory containing images"
    )
    parser.add_argument(
        "--model", type=str, required=True, help="Path to trained model"
    )
    parser.add_argument(
        "--type",
        type=str,
        default="sklearn",
        choices=["sklearn", "torch"],
        help="Model type",
    )
    parser.add_argument(
        "--output", type=str, default="predictions.csv", help="Path to save CSV results"
    )

    args = parser.parse_args()

    run_batch_inference(args.input_dir, args.model, args.type, args.output)
