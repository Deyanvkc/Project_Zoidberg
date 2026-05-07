# Pneumonia Detection - MLP & Baseline Models

Ce projet implémente deux modèles de détection de pneumonies à partir d'images de radiographies thoraciques (Chest X-Rays) :
- un **Perceptron Multicouche (MLP)** "from scratch" en Python
- un **modèle de régression logistique (Baseline)** "from scratch" en Python avec une architecture orientée objet

## 📁 Structure du Projet

```text
├── conception/
│   ├── mlp_fs/
│   │   ├── mlp.py             # Classe du modèle MLP (Logique d'entraînement)
│   │   ├── mlp_tester.py      # Classe d'évaluation et de prédiction
│   │   ├── train_mlp.py       # Script d'exécution pour lancer l'entraînement
│   │   └── test_mlp.py        # Script d'exécution pour lancer l'évaluation
│   ├── baseline_fs/           # Baseline OOP Implementation
│   │   ├── baseline_model.py  # Logistic Regression Baseline Class
│   │   ├── trainer.py         # Script to launch matrix algorithm training
│   │   └── tester.py          # Script to evaluate accuracy of saved model
│   └── utils/
│       ├── image_processor.py # Conversion, aplatissement et augmentation d'images
│       ├── math_utils.py      # Fonctions mathématiques (Sigmoid, Loss, Predict, etc.)
│       ├── model_manager.py   # Logique de sauvegarde et chargement des modèles
│       └── data_loader.py     # DataLoader Class for matrix slicing & conversion
├── data/                      # Dataset (train/test pour NORMAL et PNEUMONIA)
└── models/                    # Modèles entraînés sauvegardés (fichiers JSON)
    ├── mlp/                   # Saved MLP model weights
    └── baseline/              # Saved baseline model weights
```

---

## 🚀 MLP — Lancer un Entraînement

Pour démarrer l'entraînement du modèle MLP sur vos données, exécutez le script suivant :

```bash
python conception/mlp_fs/train_mlp.py
```

Le script va traiter les images, effectuer l'apprentissage et sauvegarder automatiquement les poids du modèle dans le dossier `models/mlp/` sous format JSON (ex: `model_mlp_55_16.json`).

## 🧪 MLP — Lancer un Test

Une fois l'entraînement terminé, vous pouvez évaluer la précision de votre modèle sur le jeu de données de test :

```bash
python conception/mlp_fs/test_mlp.py
```

Le script lira le modèle sauvegardé correspondant à vos paramètres et affichera la précision finale.

## ⚙️ MLP — Paramètres Modifiables

Vous pouvez facilement modifier le comportement et l'architecture du réseau en changeant les variables suivantes.

Dans **`conception/mlp_fs/train_mlp.py`** :
```python
neurones = 16          # Nombre de neurones composant la couche cachée
epochs = 55            # Nombre d'itérations complètes sur le jeu de données
learning_rate = 0.005  # Pas d'apprentissage pour la descente de gradient
```

Dans **`conception/mlp_fs/test_mlp.py`** :
⚠️ *Veillez à utiliser les mêmes valeurs que pour l'entraînement afin de charger le bon modèle JSON.*
```python
neurones = 16          # Doit correspondre à la valeur de l'entraînement
epochs = 55            # Doit correspondre à la valeur de l'entraînement
```

---

## 🚀 Baseline — How to Run

Make sure your virtual environment (`.venv`) is set up and the images are located internally under `data/chest_Xray`.

**1. Train the model:**
```bash
python conception/baseline_fs/trainer.py
```

**2. Test the model's accuracy:**
```bash
python conception/baseline_fs/tester.py
```

## 🧠 Baseline — Model Specifications

- **Architecture:** Procedural single-neuron (Logistic regression) implemented without deep learning frameworks.
- **Image Preprocessing:** 64x64 Greyscale conversion, rescaled to scalar range `0` and `1`.
- **Activation Function:** Custom Native Sigmoid.
- **Loss Calculation:** Binary Cross Entropy natively solved.
- **Optimizer:** Native Gradient Descent algorithm (`epochs=120`, `learning_rate=0.003`).
