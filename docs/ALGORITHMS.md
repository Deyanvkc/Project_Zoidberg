# Algorithmes — vue pédagogique

> Vue d'ensemble des trois (puis cinq) algorithmes implémentés from-scratch
> dans ce projet. Pour le code, voir `src/models/`. Pour les résultats
> chiffrés, voir le notebook 08 et le rapport HTML.

---

## Table des matières

1. [Régression Logistique](#1-régression-logistique)
2. [MLP — Multi Layer Perceptron](#2-mlp--multi-layer-perceptron)
3. [CNN — Convolutional Neural Network](#3-cnn--convolutional-neural-network)
4. [CNN multi-classes flat](#4-cnn-multi-classes-flat)
5. [Cascade hiérarchique](#5-cascade-hiérarchique)
6. [Comparaison synthétique](#6-comparaison-synthétique)

---

## 1. Régression Logistique

**Code :** [`src/models/baseline.py`](../src/models/baseline.py) — classe `BaselineModel`.

### Intuition

Chaque pixel a un poids (« importance »). La prédiction est la sigmoïde
d'une combinaison linéaire des pixels :

$$ \hat{y} = \sigma(w \cdot x + b) \quad \text{avec} \quad \sigma(z) = \frac{1}{1 + e^{-z}} $$

Si la somme pondérée est positive, on penche vers PNEUMONIA. Sinon NORMAL.

### Loss : Binary Cross-Entropy

$$ \mathcal{L}(\hat{y}, y) = -\bigl[ y \log \hat{y} + (1 - y) \log(1 - \hat{y}) \bigr] $$

Pénalise fortement les prédictions confiantes mais fausses.

### Backpropagation

La dérivée combinée sigmoid + BCE se simplifie joliment :

$$ \frac{\partial \mathcal{L}}{\partial w} = (\hat{y} - y) \cdot x \quad ; \quad \frac{\partial \mathcal{L}}{\partial b} = (\hat{y} - y) $$

C'est ce qui rend l'algorithme implémentable en 30 lignes.

### Forces

- Implémentation triviale (~50 lignes)
- Inférence quasi-instantanée
- **Interprétabilité maximale** : les 4096 poids appris peuvent être
  réorganisés en image 64×64 — on voit littéralement quels pixels comptent

### Faiblesses

- **Linéaire** : ne peut modéliser que des frontières de décision en
  hyperplan. Sur des images, c'est insuffisant
- Le flatten détruit toute information spatiale (un même motif déplacé
  de quelques pixels devient un pattern complètement différent)
- Plafonnée à ~73-75 % d'accuracy sur ce dataset

---

## 2. MLP — Multi Layer Perceptron

**Code :** [`src/models/mlp.py`](../src/models/mlp.py) — classe `MLP`.

### Architecture

Une couche cachée dense + une couche de sortie binaire.

```
Input (4096) ──► Hidden (N neurones, activation φ) ──► Output (1, sigmoid) ──► P(pneumonia)
```

Avec `N` configurable (16 par défaut, peut monter à 64-128) et `φ ∈ {sigmoid, relu}`.

### Forward pass

$$ z_1 = W_1 x + b_1 \quad ; \quad a_1 = \phi(z_1) \quad ; \quad \hat{y} = \sigma(W_2 a_1 + b_2) $$

### Backpropagation

Chain rule :

$$ \delta_2 = \hat{y} - y \quad ; \quad \delta_1 = (W_2^\top \delta_2) \odot \phi'(z_1) $$

La dérivée de l'activation cachée diffère selon `φ` :

| Activation | $\phi(z)$ | $\phi'(z)$ |
|---|---|---|
| sigmoid | $\sigma(z) = 1 / (1 + e^{-z})$ | $a (1 - a)$ |
| ReLU | $\max(0, z)$ | $1$ si $z > 0$ sinon $0$ |

> ⚠️ **ReLU laisse passer des gradients plus larges** que la sigmoïde
> (qui les atténue par $a(1-a) \le 0.25$). Avec ReLU, **diviser le `lr`
> par ~5** par rapport à la config sigmoid pour éviter la divergence.

### PCA en amont (variante notebook 04)

Au lieu de donner les 4096 pixels bruts au MLP, on les compresse via
PCA (`src/dataset/pca.py`) en gardant les ~100 composantes principales.

```python
from src.dataset.pca import PCA
pca = PCA(n_components=100).fit(X_train)
X_train_low = pca.transform(X_train)  # → (n_samples, 100)
```

Bénéfices :
- Accélère l'entraînement (moins de paramètres)
- Atténue le surapprentissage
- Préserve typiquement 80-90 % de la variance avec 100 composantes

### Forces

- La non-linéarité ajoute ~9 points d'accuracy par rapport à LR
- Toujours rapide à l'inférence
- ReLU vs sigmoïde permet d'illustrer l'effet d'un choix d'activation

### Faiblesses

- Le flatten reste un problème : pas d'invariance par translation
- Sur 4096 features bruts, surapprentissage facile sur petit dataset
- N'exploite pas la structure 2D des images

---

## 3. CNN — Convolutional Neural Network

**Code :** facade canonique [`src/models/cnn`](../src/models/cnn/), qui expose les backends historiques [`cnn/core/`](../cnn/core/) (Python pur) et [`cnn/numba/`](../cnn/numba/) (CUDA).

### Intuition

Au lieu d'apprendre un poids par pixel, on apprend de petits filtres
(typiquement 3×3 ou 5×5) qui se promènent sur toute l'image. Le même
filtre détecte le même motif **où qu'il soit dans l'image** —
c'est l'**invariance par translation**.

Le pooling sous-échantillonne pour rendre le réseau robuste aux
petits décalages.

### Architecture utilisée pour `chest_xray` 64×64

```
Input (1, 64, 64)
 ├─ Conv 16 filtres 5×5     → (16, 60, 60)
 ├─ ReLU + MaxPool 2×2      → (16, 30, 30)
 ├─ Conv 32 filtres 3×3     → (32, 28, 28)
 ├─ ReLU + MaxPool 2×2      → (32, 14, 14)
 ├─ Conv 64 filtres 3×3     → (64, 12, 12)
 ├─ ReLU + MaxPool 2×2      → (64,  6,  6)
 ├─ Flatten                 → 2304
 ├─ FC 2304 → 128 + ReLU
 └─ FC 128  →  2 + Softmax  → P(NORMAL), P(PNEUMONIA)
```

La taille de la couche FC (2304 ici) est calculée automatiquement via
`compute_fc_input_size()` — pas d'arithmétique à maintenir manuellement
si on change l'archi.

### Couches

| Couche | Forward | Backward | Paramètres |
|---|---|---|---|
| `ConvolutionalLayer` | Convolution `valid` (sans padding) | Atomic add pour gradient d'entrée | filtres, biais |
| `ReLULayer` | `max(0, x)` élémentwise | Gradient passe si input > 0 | aucun |
| `PoolingLayer` | max ou avg, stride configurable | Max : route au argmax. Avg : redistribue uniformément | aucun |
| `FlattenLayer` | (depth, h, w) → 1D | Re-shape inverse | aucun |
| `FullyConnectedLayer` | `Wx + b` | `dW = x ⊗ dy`, `dx = Wᵀ dy` | poids, biais |

Initialisation des poids : **He uniforme** (`limit = sqrt(6 / fan_in)`).

### Backend GPU

Le module `cnn/numba/` réimplémente les 5 couches via `@cuda.jit`.
Sur des images modérées (64×64), le speedup est de l'ordre de **10×–100×**
selon le GPU — passe d'heures à minutes pour un entraînement complet.

> ⚠️ Numba 0.64 ne supporte que Python 3.9-3.12. Pour 3.13+, rester
> sur le backend Python pur (lent mais portable).

### Forces

- Modélise les motifs locaux (opacités, réticulations sur radios)
- Invariance par translation
- Avec augmentation + balancing, atteint potentiellement >90 %
  d'accuracy avec un bon recall PNEUMONIA

### Faiblesses

- Très lent en Python pur (heures par epoch sur 5000 images)
- Non-interprétable (mais on peut visualiser les filtres conv pour
  voir « ce qu'il regarde » — heatmaps en notebook 05)
- Plus de parametres → besoin d'augmentation pour ne pas surapprendre

---

## 4. CNN multi-classes flat

**Code :** même `cnn/core/`, mais avec `output_size=3` et
`label_mode="trinary"` dans `PneumoniaDataset`.

Une seule passe forward → softmax 3 classes :

```
... (même conv stack que CNN binaire)
└─ FC 128 → 3 + Softmax  → P(NORMAL), P(VIRUS), P(BACTERIA)
```

Distingue les 3 classes en parallèle. Permet de répondre au bonus
« virus vs bactérie ».

---

## 5. Cascade hiérarchique

**Code :** [`src/models/hierarchical.py`](../src/models/hierarchical.py) — classe `HierarchicalClassifier`.

### Architecture

Deux modèles binaires en série :

```
                 Image radio
                     │
         ┌───────────▼────────────┐
         │  Stage 1: NORMAL vs    │
         │  PNEUMONIA (binaire)   │
         └─────┬──────────────────┘
               │
       ┌───────┴────────┐
       ▼                ▼
   NORMAL            PNEUMONIA
                       │
                ┌──────▼─────────┐
                │ Stage 2: VIRUS │
                │ vs BACTERIA    │
                └────────────────┘
```

### Décomposition probabiliste (`predict_proba`)

$$ P(\text{NORMAL}) = 1 - P(\text{pneumonia}) $$
$$ P(\text{VIRUS}) = P(\text{pneumonia}) \cdot P(\text{virus} \mid \text{pneumonia}) $$
$$ P(\text{BACTERIA}) = P(\text{pneumonia}) \cdot P(\text{bacteria} \mid \text{pneumonia}) $$

Les trois somment à 1 par construction.

### Forces

- Stage 2 se **spécialise** sur la subtilité virus / bactérie
- Modulaire : on peut ré-entraîner un seul étage si nécessaire
- Naturel pour une démarche médicale (« est-ce malade ? si oui, quel type ? »)

### Faiblesses

- **Erreurs cumulées** : si stage 1 rate, stage 2 ne peut rien rattraper
- Deux passes forward au lieu d'une → plus lent
- Plus complexe à déployer (deux checkpoints à gérer)

---

## 6. Bonus : Self-Organizing Map

**Code :** [`src/models/som.py`](../src/models/som.py) et CLI [`scripts/train_som.py`](../scripts/train_som.py).

Le SOM est entraîné sans labels sur les vecteurs d'images aplatis. Après
apprentissage, chaque neurone de la carte reçoit le label majoritaire des
images d'entraînement dont il est le BMU (*best matching unit*). La prédiction
d'une image consiste ensuite à trouver son BMU et à retourner ce label.

```bash
python scripts/train_som.py --width 8 --height 8 --epochs 10 --image-size 64 --output checkpoints/som/som_pneumonia
```

Cette approche reste un bonus exploratoire : elle fournit une projection
topologique interprétable, mais ne remplace pas les modèles principaux LR, MLP
et CNN pour le choix final.

---

## 7. Comparaison synthétique

| Critère | LR | MLP | CNN binaire | CNN flat 3 classes | Cascade | SOM |
|---|---|---|---|---|---|---|
| Capacité | Linéaire | Non-linéaire | + Invariance translation | + 3 classes | + Spécialisation | Topologique |
| Paramètres | ~4 K | ~66 K | À calculer | Idem | 2× CNN | carte × pixels |
| Coût d'entraînement | Faible | Moyen | Élevé | Élevé | 2× élevé | Moyen |
| Adapté aux images ? | ❌ | 🟡 | ✅ | ✅ | ✅ | 🟡 |
| Interprétable | ✅ poids visualisables | 🟡 | 🟡 filtres | 🟡 | 🟡 | ✅ carte 2D |
| Multi-classes ? | ❌ binaire seulement | ❌ binaire seulement | ❌ binaire | ✅ | ✅ | ✅ si labellisé |

Pour les **chiffres réels** (accuracy, recall, F1, AUC), voir le
notebook 08 (`08_final_comparison.ipynb`) et le rapport HTML final.

---

## Lien avec les notebooks

| Algorithme | Notebook |
|---|---|
| Régression Logistique | [`03_baseline_lr.ipynb`](../notebooks/03_baseline_lr.ipynb) |
| MLP | [`04_mlp.ipynb`](../notebooks/04_mlp.ipynb) |
| CNN | [`05_cnn.ipynb`](../notebooks/05_cnn.ipynb) |
| Cascade | [`06_hierarchical_models.ipynb`](../notebooks/06_hierarchical_models.ipynb) |
| SOM bonus | CLI [`scripts/train_som.py`](../scripts/train_som.py) |
| Comparaison finale | [`08_final_comparison.ipynb`](../notebooks/08_final_comparison.ipynb) |
