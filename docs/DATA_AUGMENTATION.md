# Variation des données & augmentation (issue #43)

> Comment le dataset varie-t-il, et comment on génère des versions
> supplémentaires pour entraîner sur plus de cas — sans fabriquer d'images
> médicalement fausses.

Voir aussi : [`DATASET.md`](DATASET.md) (inventaire), le notebook
[`01_eda_pneumonia`](../notebooks/01_eda_pneumonia.ipynb) (EDA) et le notebook
[`02_data_augmentation`](../notebooks/02_data_augmentation.ipynb) (visualisation
des augmentations). Code : [`src/dataset/augmentation.py`](../src/dataset/augmentation.py).

---

## 1. De quoi le dataset varie-t-il ?

Le Chest X-Ray Pneumonia (Kermany 2018) n'est pas homogène. Les sources de
variation mesurées dans le notebook 01 :

| Axe de variation | Constat | Conséquence |
|---|---|---|
| **Résolution** | largeurs/hauteurs très dispersées (de ~400 px à >1800 px), médiane largement > 64×64 | le resize 64×64 perd du détail ; marge pour tester 128×128 |
| **Ratio d'aspect** | non constant (images plus larges que hautes et inversement) | le resize carré déforme légèrement |
| **Intensité** | histogrammes de gris décalés entre NORMAL et PNEUMONIA | une normalisation mean/std peut aider |
| **Cadrage** | thorax plus ou moins centré, parfois coupé | motivation directe du test de robustesse spatiale (#9) |
| **Artefacts** | marqueurs « R/L », flèches, étiquettes hôpital sur certaines images | risque que le modèle apprenne l'artefact, pas la pathologie |
| **Déséquilibre** | 74 % PNEUMONIA en train (3875 vs 1341) | l'accuracy seule est trompeuse → voir [`METRICS.md`](METRICS.md) |
| **Sous-types** | ~3:1 bacteria:virus dans PNEUMONIA | tâche fine traitée par le modèle hiérarchique (notebook 06) |

**Le `val/` officiel est inutilisable** (16 images). On génère un split
stratifié sur `train/` à la place (`src/dataset/splits.py`).

---

## 2. Pourquoi augmenter

Avec ~5 200 images d'entraînement et un fort déséquilibre, le modèle voit peu
de variantes d'un même cas. L'augmentation crée à la volée des versions
plausiblement différentes (patient positionné autrement, machine calibrée
autrement) pour :

- **élargir la diversité** vue par le modèle → meilleure généralisation ;
- **rééquilibrer** en pratique : on peut sur-générer la classe minoritaire
  (complémentaire de l'oversampling de [`balancing.py`](../src/dataset/balancing.py)).

---

## 3. Catalogue d'augmentations (implémenté)

Toutes dans `src/dataset/augmentation.py`, appliquées en pipeline avec une
probabilité `p` par étage. Chaque transformation est **justifiée
médicalement** — c'est le critère de sélection.

| Augmentation | Plage par défaut | Justification physique / médicale |
|---|---|---|
| `rotation` | ±10° | positionnement du patient sur la table |
| `translation` | ±5 px | centrage variable du thorax |
| `zoom` | scale ∈ [0.9, 1.1] | distance source–détecteur variable |
| `brightness` | facteur ∈ [0.8, 1.2] | calibrage d'exposition de la machine |
| `contrast` | facteur ∈ [0.8, 1.2] | idem (fenêtrage) |
| `blur` | rayon ∈ [0, 0.8] | léger flou de mouvement respiratoire |
| `noise_gaussian` | σ ≈ 5/255 | bruit électronique du capteur |
| `noise_poisson` | ~50 photons | bruit photonique (plus fidèle physiquement) |

### Interdites — et pourquoi

| Transformation | Raison du refus |
|---|---|
| `horizontal_flip` | inverse l'asymétrie cardiaque (cœur à gauche) → image anatomiquement fausse |
| `vertical_flip` | aucun sens médical (tête en bas) |

Le pipeline **lève une `ValueError`** si on tente d'enregistrer un flip : la
contrainte est codée, pas seulement documentée (`_FORBIDDEN_AUGS`).

---

## 4. Utilisation

```python
from src.dataset.augmentation import AugmentationPipeline

pipe = AugmentationPipeline([
    ("rotation",   {"max_angle": 10, "p": 0.5}),
    ("brightness", {"factor_range": (0.8, 1.2), "p": 0.5}),
    ("contrast",   {"factor_range": (0.8, 1.2), "p": 0.5}),
    ("blur",       {"max_radius": 0.5, "p": 0.3}),
])
img_aug = pipe(img)   # PIL.Image -> PIL.Image
```

Branchée directement dans le loader :

```python
from src.dataset.loader import PneumoniaDataset

ds = PneumoniaDataset(
    root="data/chest_xray/train", image_size=64, output_format="tensor3d",
    augmentations=["rotation", "contrast"], balance_strategy="oversample",
)
X, y = ds.load()
```

Le notebook 02 affiche chaque augmentation isolément puis le pipeline complet,
et vérifie qu'aucune ne rend l'image méconnaissable.

---

## 5. Ce que ça apporte (et ses limites)

- **Gain** : régularise, réduit le sur-apprentissage sur les artefacts, et
  fournit un levier de rééquilibrage orthogonal à l'oversampling.
- **Limite** : l'augmentation ne crée pas de *vraie* information nouvelle ; au
  delà d'un facteur ~×4 elle répète surtout du signal existant. Le notebook 02
  mesure la variance des features avant/après pour le visualiser.
- **À ne pas faire** : augmenter le set de test/validation — il doit rester
  représentatif des conditions réelles.
