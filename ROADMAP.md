# Roadmap — Chantiers restants T-DEV-810 Zoidberg 2.0

> Plan d'action concret et ordonné pour finir le projet. Chaque étape liste les fichiers à créer / modifier, les changements précis à apporter, et une estimation d'effort. À lire en complément de [`RECAP.md`](./RECAP.md) qui décrit l'état actuel.

---

## Vue d'ensemble — chemin critique

```
J1–J2  : Étape 1 — CNN sur chest_Xray         🔴 Bloquant
J3     : Étape 2 — Module metrics.py partagé  🔴 Bloquant
J4     : Étape 3 — K-Fold Cross-Validation    🔴 Bloquant
J4 PM  : Étape 4 — Vérifier save/load 3 algos 🟡 Important
J5     : Étape 5 — ReLU + PCA sur MLP         🟡 Important
J6     : Étape 6 — Bonus 3 classes            🟢 Nice-to-have
J7     : Buffer + slides + démo
```

Légende :
- 🔴 **Bloquant** — sans ça, le projet n'est pas soutenable
- 🟡 **Important** — gros gain qualitatif, mais pas bloquant
- 🟢 **Nice-to-have** — bonus du sujet ou polish

---

## 🔴 Étape 1 — Brancher le CNN sur `chest_Xray`

**Pourquoi en premier** : sans ça, impossible de comparer le CNN aux deux autres algos sur le même dataset. Tout le reste perd son sens.

**Branche cible** : `cnn/training_dashboard` (ou nouvelle branche `cnn/pneumonia_pipeline`)

### 1.1 Créer un loader pneumonie

**Fichier à créer** : `train_pneumonia.py` à la racine, calqué sur `train_mnist.py`.

Différences avec MNIST :
- Lecture via Pillow au lieu du format IDX
- Chemins : `data/chest_Xray/{train,test}/{NORMAL,PNEUMONIA}/`
- Tenseurs **3D `(1, 64, 64)`** (1 channel, niveaux de gris) — surtout pas flatten, on garde la structure 2D pour le CNN
- Labels one-hot binaires `[1, 0]` / `[0, 1]` (ou 3 classes pour le bonus, voir §6)

Squelette :

```python
from PIL import Image
from pathlib import Path

def to_cnn_tensor_64(image_path):
    img = Image.open(image_path).convert('L').resize((64, 64))
    pixels = list(img.getdata())  # ⚠️ getdata() pas get_flattened_data()
    channel = []
    idx = 0
    for _ in range(64):
        row = []
        for _ in range(64):
            row.append(pixels[idx] / 255.0)
            idx += 1
        channel.append(row)
    return [channel]  # shape (1, 64, 64)

def build_pneumonia_subset(data_dir: Path):
    dataset, targets, raw_labels = [], [], []
    for label, class_name in enumerate(["NORMAL", "PNEUMONIA"]):
        class_dir = data_dir / class_name
        for img_path in sorted(class_dir.iterdir()):
            if img_path.name.startswith('.'):
                continue
            dataset.append(to_cnn_tensor_64(img_path))
            targets.append([1.0, 0.0] if label == 0 else [0.0, 1.0])
            raw_labels.append(label)
    return dataset, targets, raw_labels
```

> ⚠️ **Note** : `data_loader.py` et `image_processor.py` des branches baseline/MLP utilisent `img.get_flattened_data()` qui n'est pas une méthode standard Pillow. Vérifier ce point au passage — la méthode standard est `img.getdata()`.

### 1.2 Adapter l'architecture du réseau

**Fichier à modifier** : `train_mnist.py:185-218` (la fonction `build_network`), ou créer une version dédiée dans `train_pneumonia.py`.

Pour 64×64 il faut typiquement plus de couches conv/pool pour réduire la dimension spatiale. Exemple de stack proposé :

```python
conv_pool_specs = [
    {"type": "conv", "nb_filters": 16, "filter_size": 5},   # 64→60
    {"type": "pool", "stride": 2},                           # 60→30
    {"type": "conv", "nb_filters": 32, "filter_size": 3},   # 30→28
    {"type": "pool", "stride": 2},                           # 28→14
    {"type": "conv", "nb_filters": 64, "filter_size": 3},   # 14→12
    {"type": "pool", "stride": 2},                           # 12→6
]
fc_input_size = compute_fc_input_size((1, 64, 64), conv_pool_specs)
# fc_input_size = 64 × 6 × 6 = 2304

layers = [
    ConvolutionalLayer(nb_filters=16, filter_size=5, input_depth=1),
    ReLULayer(),
    PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),
    ConvolutionalLayer(nb_filters=32, filter_size=3, input_depth=16),
    ReLULayer(),
    PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),
    ConvolutionalLayer(nb_filters=64, filter_size=3, input_depth=32),
    ReLULayer(),
    PoolingLayer(pool_size=2, stride=2, pooling_mode="max", padding=False),
    FlattenLayer(),
    FullyConnectedLayer(input_size=fc_input_size, output_size=128),
    ReLULayer(),
    FullyConnectedLayer(input_size=128, output_size=2),  # binaire
]
return NeuralNetwork(layers=layers, problem_type=ProblemType.BINARY)
```

`compute_fc_input_size` calcule la taille FC automatiquement → pas d'arithmétique manuelle.

### 1.3 Bascule binaire

- `ProblemType.MULTI_CLASS` → `ProblemType.BINARY`
- Dernière couche FC : `output_size=2` (one-hot binaire) ou `output_size=1` (sigmoïde directe). Le helper unifié de `cnn/core/helpers.py` gère déjà BINARY avec `_combined_sigmoid_binary_cross_entropy_derivative`.

### 1.4 Câbler le dashboard

**Fichiers à modifier** :
- `apps/api/services/mnist_service.py` → renommer en `dataset_service.py` ou ajouter une route parallèle
- `apps/api/schemas.py` → ajouter `dataset: Literal["mnist", "pneumonia"]` dans les `TrainStartRequest`, `EvaluateRequest`, `PredictRequest`
- `apps/api/services/training_manager.py:_train_worker` → choisir le loader selon le champ `dataset`
- `apps/web/src/features/train/components/train-section.tsx` → ajouter un `<Select>` « Dataset »
- `apps/web/src/features/predict/components/drawing-canvas.tsx` → désactiver pour pneumonie (ou doubler par un upload d'image)

### 1.5 Premier entraînement de validation

Une fois tout câblé :
```bash
python train_pneumonia.py --epochs 5 --train-limit 500 --backend numba
```
Vérifier que la loss descend, que l'accuracy de probe progresse, et que le checkpoint se sauvegarde correctement.

**Estimation** : 1 à 2 jours.

---

## 🔴 Étape 2 — Module `metrics.py` partagé

**Pourquoi** : on ne peut pas comparer rigoureusement les algos avec juste l'accuracy sur un dataset déséquilibré (~75 % de PNEUMONIA dans `chest_Xray` train).

**Fichier à créer** : `src/metrics.py` à la racine.

Toutes les métriques codées **à la main** (cohérent avec la contrainte from-scratch).

```python
def confusion_matrix(y_true, y_pred, n_classes=2):
    """Retourne une matrice n_classes × n_classes."""
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix

def precision_recall_f1(y_true, y_pred, n_classes=2):
    """Retourne {class: {precision, recall, f1}} + macro/weighted averages."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    results = {}
    for c in range(n_classes):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n_classes) if r != c)
        fn = sum(cm[c][r] for r in range(n_classes) if r != c)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        results[c] = {"precision": precision, "recall": recall, "f1": f1}
    return results

def roc_auc(y_true, y_proba):
    """Aire sous la courbe ROC pour un problème binaire.

    y_true: liste de 0/1
    y_proba: liste de probabilités d'appartenir à la classe 1
    """
    pairs = sorted(zip(y_proba, y_true), key=lambda x: -x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    tpr_points, fpr_points = [0.0], [0.0]
    tp = fp = 0
    for proba, label in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr_points.append(tp / n_pos)
        fpr_points.append(fp / n_neg)

    # Aire par méthode des trapèzes
    auc = 0.0
    for i in range(1, len(fpr_points)):
        auc += (fpr_points[i] - fpr_points[i-1]) * (tpr_points[i] + tpr_points[i-1]) / 2
    return auc

def classification_report(y_true, y_pred, y_proba=None, n_classes=2):
    """Rapport complet : accuracy + per-class P/R/F1 + AUC + matrice de confusion."""
    ...
```

### Brancher dans les 3 algos

- `conception/baseline_fs/tester.py` → remplacer `bonnes_predictions / len(X_test)` par `classification_report(...)`
- `conception/mlp_fs/mlp_tester.py` → idem
- `apps/api/services/mnist_service.py:evaluate_saved_model` → enrichir `EvaluateResponse` avec les nouvelles métriques
- `apps/api/schemas.py:EvaluateResponse` → ajouter `precision_per_class`, `recall_per_class`, `f1_per_class`, `roc_auc`, `confusion_matrix`
- `apps/web/src/features/evaluate/components/evaluate-section.tsx` → afficher les nouvelles métriques (tableau + matrice de confusion)

**Estimation** : 1 jour.

---

## 🔴 Étape 3 — K-Fold Cross-Validation stratifiée

**Pourquoi** : un seul split train/test fige le score à un échantillon donné. Sur 600 images de NORMAL et 4000 de PNEUMONIA (approximation du vrai dataset), un score peut varier de ±5 % selon le split. K-Fold lisse ça.

**Fichier à créer** : `src/cross_validation.py`.

```python
import random

def stratified_k_fold(y, k=5, seed=42):
    """Yield k tuples (train_idx, test_idx).

    Le ratio des classes est préservé dans chaque fold (stratification).
    """
    rng = random.Random(seed)
    by_class = {}
    for idx, label in enumerate(y):
        by_class.setdefault(label, []).append(idx)

    for class_indices in by_class.values():
        rng.shuffle(class_indices)

    folds = [[] for _ in range(k)]
    for class_indices in by_class.values():
        for i, idx in enumerate(class_indices):
            folds[i % k].append(idx)

    for i in range(k):
        test_idx = folds[i]
        train_idx = [idx for j in range(k) if j != i for idx in folds[j]]
        yield train_idx, test_idx

def run_cv(model_factory, X, y, k=5, seed=42):
    """Entraîne k modèles, retourne la liste des metrics par fold + l'agrégat.

    model_factory: callable () -> model frais entraînable
    """
    fold_results = []
    for fold_i, (train_idx, test_idx) in enumerate(stratified_k_fold(y, k, seed)):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_test  = [X[i] for i in test_idx]
        y_test  = [y[i] for i in test_idx]

        model = model_factory()
        model.train(X_train, y_train, ...)

        y_pred  = [argmax(model.predict(x)) for x in X_test]
        y_proba = [model.predict(x)[1] for x in X_test]  # P(class=1)
        fold_results.append(classification_report(y_test, y_pred, y_proba))

    return fold_results, aggregate(fold_results)  # mean ± std
```

### Script de comparaison globale

**Fichier à créer** : `scripts/compare_algos.py`.

```python
"""
Lance K-Fold sur les 3 algos et affiche le tableau comparatif final.

Usage:
    python scripts/compare_algos.py --k 5 --seed 42
"""
# 1. Charger chest_Xray complet (train + test concaténés)
# 2. Pour chaque algo (LR, MLP, CNN):
#    - Définir un model_factory()
#    - Lancer run_cv(...)
#    - Stocker les résultats agrégés
# 3. Afficher le tableau:
#    | Algo | Accuracy | Recall  | F1     | AUC    |
#    | LR   | 73 ± 2 % | 78 ± 4 %| 76 ± 3%| 0.81 ± 0.03 |
#    | MLP  | 82 ± 2 % | ...     | ...    | ...    |
#    | CNN  | 89 ± 1 % | ...     | ...    | ...    |
```

> ⚠️ Le CNN est lent — sur un 5-fold avec ~5000 images, compter ~5–10h GPU. Prévoir un sous-échantillonnage (`epoch_limit=500`) pour la première passe et le full run en overnight.

**Estimation** : 1 jour si les 3 algos partagent la même API ; 2 jours sinon (voir §8.2 pour l'unification de l'API).

---

## 🟡 Étape 4 — Vérifier save/load sur les 3 algos

**Fichier à créer** : `tests/test_persistence.py`.

Pour chaque algo, écrire :

```python
def test_save_load_baseline():
    model = BaselineModel()
    model.train(X_train, y_train, epochs=10, learning_rate=0.005)
    score_before = evaluate(model, X_test, y_test)
    model.save_model(epochs=10)

    model2 = BaselineModel()
    model2.load_model(epochs=10)
    score_after = evaluate(model2, X_test, y_test)

    assert abs(score_before - score_after) < 1e-9, "save/load corrompt le modèle"
```

Idem pour MLP et CNN. Si tout passe → tu peux démontrer le projet sans re-train. Si ça plante → bug critique à corriger avant la démo.

**Estimation** : 2-3 heures.

---

## 🟡 Étape 5 — Améliorations MLP

### 5.1 ReLU sur la couche cachée

**Fichier à modifier** : `conception/mlp_fs/mlp.py`.

Avant (forward) :
```python
A1[j] = MathUtils.predict(x_i, self.W1[j], self.B1[j])  # sigmoid
```

Après :
```python
z1_j = sum(self.W1[j][k] * x_i[k] for k in range(len(x_i))) + self.B1[j]
A1[j] = max(0, z1_j)  # ReLU
```

Pour la backprop, remplacer la dérivée sigmoid `A1[j] × (1 − A1[j])` par la dérivée ReLU :
```python
relu_grad = 1.0 if A1[j] > 0 else 0.0
dz1_j = self.W2[j] * dz2 * relu_grad
```

Garde la sigmoid sur la sortie (problème binaire).

> 💡 Ajuster le learning rate : ReLU laisse passer des gradients plus larges que la sigmoid, donc lr=0.005 peut diverger. Démarrer à 0.001 et augmenter si stable.

### 5.2 PCA en amont

**Fichier à créer** : `conception/utils/pca.py` from-scratch.

```python
import numpy as np  # autorisé ici, c'est de l'algèbre linéaire pure

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.mean = None
        self.components = None

    def fit(self, X):
        X = np.array(X)
        self.mean = X.mean(axis=0)
        X_centered = X - self.mean
        cov = np.cov(X_centered, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # eigh retourne en ordre croissant; on prend les top-K en inversant
        idx = np.argsort(eigvals)[::-1][:self.n_components]
        self.components = eigvecs[:, idx].T
        return self

    def transform(self, X):
        X = np.array(X)
        return ((X - self.mean) @ self.components.T).tolist()
```

Brancher entre `ImageProcessor.conversion_img` et `MLP.train` :

```python
# Dans train_mlp.py
pca = PCA(n_components=100).fit(X_train)
X_train_reduced = pca.transform(X_train)
# ... entraîner sur X_train_reduced (input_size = 100 au lieu de 4096)
```

> ⚠️ Le PCA fitté sur le train doit être sauvegardé et rechargé pour l'inférence sur le test (sinon les composantes sont différentes et les prédictions n'ont aucun sens). Étendre `model_manager.py` pour sauvegarder le triplet `(pca_mean, pca_components, mlp_weights)`.

**Estimation** : 1 jour pour ReLU + PCA combinés.

---

## 🟢 Étape 6 — Bonus 3 classes (NORMAL / VIRUS / BACTERIE)

Le sous-dossier `data/chest_Xray/train/PNEUMONIA/` contient :
- `person_*_virus_*.jpeg`
- `person_*_bacteria_*.jpeg`

**Modifications** (MLP et CNN seulement, la baseline reste binaire) :

1. **Loader** — détection de la sous-classe via regex :
   ```python
   if "virus" in img_path.name.lower():
       label = 1  # virus
   elif "bacteria" in img_path.name.lower():
       label = 2  # bacteria
   else:
       label = 0  # normal
   ```

2. **Architecture** — passer en `ProblemType.MULTI_CLASS`, dernière couche FC `output_size=3`, activation softmax

3. **Métriques** — appeler `classification_report(..., n_classes=3)` au lieu de 2

4. **Dashboard** — afficher 3 classes au lieu de 2 dans `evaluate-section.tsx`

**Estimation** : 1/2 journée.

---

## 🟢 Étape 7 — Tests unitaires sur les couches CNN

**Pourquoi** : avant de partir sur des trainings longs, s'assurer que la backprop est numériquement correcte.

**Fichier à créer** : `tests/test_gradients.py`.

```python
EPS = 1e-5
TOL = 1e-3  # tolérance numérique relative

def gradient_check(layer, x, output_grad):
    """Compare le gradient analytique avec une approximation par différences finies."""
    # Gradient analytique
    layer.forward(x)
    grad_analytic = layer.backward(output_grad)

    # Gradient numérique
    grad_numeric = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        x[idx] += EPS
        y_plus = layer.forward(x)
        x[idx] -= 2 * EPS
        y_minus = layer.forward(x)
        x[idx] += EPS  # restore

        grad_numeric[idx] = sum(
            (yp - ym) * og / (2 * EPS)
            for yp, ym, og in zip(flatten(y_plus), flatten(y_minus), flatten(output_grad))
        )

    rel_error = abs(grad_analytic - grad_numeric) / (abs(grad_analytic) + abs(grad_numeric) + 1e-10)
    assert rel_error.max() < TOL, f"Gradient mismatch: {rel_error.max()}"

# Tester chaque couche individuellement
def test_conv_gradient(): ...
def test_pool_gradient(): ...
def test_fc_gradient(): ...
def test_relu_gradient(): ...
def test_flatten_gradient(): ...
```

Une fois passé : confiance totale dans la backprop, plus de doute lors des trainings longs.

**Estimation** : 1 jour.

---

## 🟢 Étape 8 — Hygiène et consolidation (en parallèle, non-bloquant)

### 8.1 Branche `main` à clarifier

Le `main` actuel contient un squelette obsolète (Docker, scikit-learn, notebooks). Deux options :
- **A** — merger `cnn/training_dashboard` dans `main` une fois le pneumonie pipeline fini
- **B** — créer une branche `archive/initial-scaffold` et reset `main` sur le travail réel

### 8.2 Format de sauvegarde unifié

Migrer baseline et MLP vers le format `format_version: 2` du CNN :
- Implémenter `get_config()` / `from_config()` dans `BaselineModel` et `MLP`
- Adapter `model_io.py:save_model` pour gérer ces nouveaux types
- Bénéfice : un évaluateur générique `evaluate(model_path)` marche pour les 3 algos
- Permet aussi d'ajouter une page « comparaison » dans le dashboard

### 8.3 Pipeline data unifié

Créer un module `dataset/` à la racine avec :
- `dataset/pneumonia.py` — loader unique (renvoie soit flat 1D pour LR/MLP, soit 3D pour CNN, via un paramètre)
- Supprimer les `conception/utils/data_loader.py` et `conception/utils/image_processor.py` redondants

**Estimation** : 1-2 jours d'hygiène, à faire après que tout fonctionne.

---

## Récapitulatif effort total

| Étape | Effort | Priorité |
|---|---|---|
| 1. CNN sur `chest_Xray` | 1-2 j | 🔴 |
| 2. Module `metrics.py` | 1 j | 🔴 |
| 3. K-Fold CV | 1-2 j | 🔴 |
| 4. Vérifier save/load | 0.25 j | 🟡 |
| 5. ReLU + PCA sur MLP | 1 j | 🟡 |
| 6. Bonus 3 classes | 0.5 j | 🟢 |
| 7. Tests gradient CNN | 1 j | 🟢 |
| 8. Hygiène (format unifié, main) | 1-2 j | 🟢 |
| **Total chemin critique** | **~5 j** | (1+2+3+4) |
| **Total avec améliorations** | **~7-8 j** | (+5) |
| **Total full polish** | **~10 j** | (+6+7+8) |

À adapter selon le nombre de personnes qui travaillent en parallèle. L'étape 1 (CNN sur pneumonie) débloque tout le reste — c'est la priorité absolue.
