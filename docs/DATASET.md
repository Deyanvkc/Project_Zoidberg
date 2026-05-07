# Dataset — Chest X-Ray Pneumonia

> Document à compléter avec l'analyse exploratoire du dataset.

## Source

Dataset Kaggle « Chest X-Ray Images (Pneumonia) ».

## Procédure d'obtention

À compléter — voir `scripts/download_dataset.py`.

## Structure attendue

```
data/chest_Xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── test/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

## Statistiques à mesurer

- Nombre d'images par classe et par split
- Distribution des dimensions originales
- Ratio NORMAL : PNEUMONIA (déséquilibre)
- Identification VIRUS vs BACTERIE dans les noms de fichiers

## Stratégie de preprocessing

À documenter — voir aussi `notebooks/01_eda_pneumonia.ipynb`.
