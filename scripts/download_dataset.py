"""Téléchargement automatisé du dataset Chest X-Ray Pneumonia (Kaggle).

Usage:
    python scripts/download_dataset.py [--dest dataset]

Le script doit :
1. Vérifier si les données existent déjà (skip si oui)
2. Télécharger l'archive Kaggle (via ``kaggle`` CLI ou python api)
3. Extraire et vérifier la structure attendue ``{train,test,val}/{NORMAL,PNEUMONIA}/``
4. Logger un résumé (nombre d'images par classe et par split)
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

def download_and_extract_dataset(dest_dir: Path):
    """Télécharge et extrait le dataset depuis Kaggle."""
    dataset_id = "paultimothymooney/chest-xray-pneumonia"
    print(f"Downloading dataset '{dataset_id}' to '{dest_dir}'...")
    
    try:
        import kaggle
        # Nécessite ~/.kaggle/kaggle.json
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(dataset_id, path=dest_dir, unzip=True)
        print("Download and extraction completed via Python API.")
    except Exception as e:
        print(f"Error: Failed to download the dataset. Exception: {e}")
        print("Please ensure your Kaggle credentials are set in ~/.kaggle/kaggle.json")
        print("or that the KAGGLE_USERNAME / KAGGLE_KEY environment variables are defined.")
        sys.exit(1)

def verify_structure(dest_dir: Path):
    """Vérifie l'arborescence et affiche un résumé des images."""
    # Recherche du dossier 'train' racine
    base_dir = None
    for path in dest_dir.rglob('train'):
        if path.is_dir() and (path / 'NORMAL').exists() and (path / 'PNEUMONIA').exists():
            base_dir = path.parent
            break
            
    if not base_dir:
        print(f"Error: Expected structure 'train/{{NORMAL,PNEUMONIA}}' not found in {dest_dir}")
        sys.exit(1)
            
    splits = ["train", "test", "val"]
    classes = ["NORMAL", "PNEUMONIA"]
    
    summary = {}
    total_images = 0
    
    # Comptage des images par dossier
    for split in splits:
        summary[split] = {}
        for cls in classes:
            cls_dir = base_dir / split / cls
            if not cls_dir.exists():
                summary[split][cls] = 0
                continue
            
            count = len(list(cls_dir.glob("*.jpeg")))
            summary[split][cls] = count
            total_images += count

    # Affichage du résumé
    print("\n--- Dataset Summary ---")
    for split in splits:
        print(f"Split: {split.upper()}")
        for cls in classes:
            print(f"  {cls}: {summary[split][cls]} images")
    print(f"Total images: {total_images}")
    print("--------------------------\n")
    
    if total_images == 0:
        print("Error: No images found.")
        sys.exit(1)

def main():
    """Point d'entrée du script."""
    parser = argparse.ArgumentParser(description="Téléchargement dataset Chest X-Ray Pneumonia.")
    parser.add_argument("--dest", type=str, default="dataset", help="Dossier destination parent")
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    # Vérifie si le dataset est déjà présent pour éviter un re-téléchargement
    already_exists = False
    for path in dest_dir.rglob('train'):
        if path.is_dir() and (path / 'NORMAL').exists() and (path / 'PNEUMONIA').exists():
            already_exists = True
            break
            
    if already_exists:
        print(f"Dataset already exists in {dest_dir}. Skipping download.")
    else:
        download_and_extract_dataset(dest_dir)
        
    verify_structure(dest_dir)

if __name__ == "__main__":
    main()