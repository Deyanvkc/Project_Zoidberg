# Pneumonia Detection - Multilayer Perceptron (MLP)

Ce projet implémente un réseau de neurones de type Perceptron Multicouche (MLP) "from scratch" en Python pour la détection de pneumonies à partir d'images de radiographies thoraciques (Chest X-Rays).

## 📁 Structure du Projet

```text
├── conception/
│   ├── mlp_fs/
│   │   ├── mlp.py             # Classe du modèle MLP (Logique d'entraînement)
│   │   ├── mlp_tester.py      # Classe d'évaluation et de prédiction
│   │   ├── train_mlp.py       # Script d'exécution pour lancer l'entraînement
│   │   └── test_mlp.py        # Script d'exécution pour lancer l'évaluation
│   └── utils/
│       ├── image_processor.py # Conversion, aplatissement et augmentation d'images
│       ├── math_utils.py      # Fonctions mathématiques (Sigmoid, Loss, Predict, etc.)
│       └── model_manager.py   # Logique de sauvegarde et chargement des modèles
├── data/                      # Dataset (train/test pour NORMAL et PNEUMONIA)
└── models/                    # Modèles entraînés sauvegardés (fichiers JSON)
```

## 🚀 Lancer un Entraînement

Pour démarrer l'entraînement du modèle sur vos données, exécutez le script suivant :

```bash
python conception/mlp_fs/train_mlp.py
```

Le script va traiter les images, effectuer l'apprentissage et sauvegarder automatiquement les poids du modèle dans le dossier `models/mlp/` sous format JSON (ex: `model_mlp_55_16.json`).

## 🧪 Lancer un Test

Une fois l'entraînement terminé, vous pouvez évaluer la précision de votre modèle sur le jeu de données de test :

```bash
python conception/mlp_fs/test_mlp.py
```

Le script lira le modèle sauvegardé correspondant à vos paramètres et affichera la précision finale.

## ⚙️ Paramètres Modifiables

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
