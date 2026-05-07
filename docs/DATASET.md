# Dataset — Chest X-Ray Pneumonia

> Ce document sera complété par **EPIC 1** (EDA + acquisition automatisée).

## Source

Dataset Kaggle « Chest X-Ray Images (Pneumonia) ».

## Procédure d'obtention

À compléter — voir `scripts/download_dataset.py` (EPIC 1).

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

## Statistiques (à mesurer dans EPIC 1)

- Nombre d'images par classe et par split
- Distribution des dimensions originales
- Ratio NORMAL : PNEUMONIA (déséquilibre)
- Identification VIRUS vs BACTERIE dans les noms de fichiers

## Stratégie de preprocessing

À documenter — voir aussi `RECAP.md` § 3 et `notebooks/01_eda_pneumonia.ipynb`.
