# Dataset — Chest X-Ray Pneumonia

> Compagnon textuel du notebook [`notebooks/01_eda_pneumonia.ipynb`](../notebooks/01_eda_pneumonia.ipynb).
> Lecture rapide (5 min) — pour la version visuelle avec figures, exécuter le notebook.

---

## Source et licence

- **Origine** : dataset Kaggle « Chest X-Ray Images (Pneumonia) » (Kermany et al., 2018).
- **Citation** : Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data, V2.
- **Licence** : CC BY 4.0 — utilisable pour la recherche et l'enseignement avec attribution.

## Procédure d'obtention

Le dataset n'est **pas committé dans le dépôt** (volumineux + licence). Deux options :

```bash
# Option 1 — via Kaggle CLI (nécessite kaggle.json configuré)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip -d data/

# Option 2 — script automatisé (à implémenter)
python scripts/download_dataset.py
```

## Structure attendue

```
data/chest_Xray/
├── train/
│   ├── NORMAL/          # radiographies sans pneumonie
│   └── PNEUMONIA/       # *_virus_*.jpeg + *_bacteria_*.jpeg
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Les sous-classes `VIRUS` / `BACTERIA` sont encodées dans le nom de fichier
(`person_<id>_virus_<n>.jpeg` ou `person_<id>_bacteria_<n>.jpeg`).

## Statistiques

### Volume par split × classe

| Split | NORMAL | PNEUMONIA (VIRUS / BACTERIA) | Total |
|---|---|---|---|
| `train` | 1 341 | 3 875 (1 345 / 2 530) | 5 216 |
| `val`   | 8     | 8 (0 / 8)             | 16 |
| `test`  | 234   | 390 (148 / 242)       | 624 |

Source : recomptage local de `data/chest_Xray/` sur les fichiers
`.jpg` / `.jpeg` / `.png`.

### Résolutions

| Classe | width médiane | height médiane | min | max |
|---|---|---|---|---|
| NORMAL    | 1 654 | 1 323 | 912×496 | 2 916×2 713 |
| PNEUMONIA | 1 160 | 776   | 384×127 | 2 772×2 304 |

> Cible actuelle des modèles LR/MLP/CNN from-scratch : 64×64 par défaut.
> Les images sources sont largement plus grandes ; tester 128×128 ou 224×224
> peut avoir du sens pour le CNN, mais coûte beaucoup plus en temps de calcul
> et en mémoire.

Source : recomptage local avec Pillow sur `data/chest_Xray/`.

### Déséquilibre des classes

Comptes mesurés (dataset Kaggle officiel) :

| Split | NORMAL | PNEUMONIA | Total | % PNEUMONIA |
|---|---|---|---|---|
| `train` | 1 341 | 3 875 | 5 216 | 74.3 % |
| `test`  | 234   | 390   | 624   | 62.5 % |
| `val`   | 8     | 8     | 16    | 50.0 % |

Conséquences pratiques :

- **Majority baseline** sur train = 74.3 % d'accuracy en prédisant toujours « PNEUMONIA » → l'**accuracy seule n'est pas exploitable**, il faut au minimum Recall + F1 + ROC-AUC.
- Le déséquilibre est traité via les stratégies du module `src/dataset/balancing.py` (oversample / undersample / class_weight).

### Le split `val/` officiel est trop petit

Le dossier `val/` du dataset Kaggle ne contient que **16 images** (8 NORMAL + 8 PNEUMONIA), ce qui est **insuffisant pour une vraie validation** (variance énorme du score, pas de stratification possible).

**Stratégie retenue** : on **ignore** le `val/` officiel et on génère un split stratifié sur `train/` à la volée via `src.dataset.splits.stratified_train_val_split(y, val_ratio=0.15)`. Le `test/` reste utilisé tel quel pour le score final.

## Stratégie de preprocessing

Décisions prises à l'issue de l'analyse exploratoire :

1. **Conversion en niveaux de gris** (`Image.convert('L')`) — la couleur n'apporte rien sur radiographie.
2. **Redimensionnement** à 64×64 par défaut pour LR/MLP/CNN from-scratch.
3. **Normalisation** par division par 255 → ∈ [0, 1].
   *Pourquoi ça accélère la convergence :* les pixels bruts sont dans [0, 255].
   Avec des entrées de cette amplitude, la combinaison linéaire `w·x + b`
   produit des pré-activations énormes qui **saturent** la sigmoïde (gradient
   ≈ 0) et font **exploser** les gradients dans les couches denses ; il faut
   alors un `learning rate` minuscule pour ne pas diverger. Ramener les pixels
   dans [0, 1] met toutes les features à la même échelle : la surface de perte
   est mieux **conditionnée** (courbures comparables selon les axes), donc la
   descente de gradient prend des pas équilibrés et atteint le minimum en
   nettement moins d'epochs. C'est le même principe que la standardisation
   amont de la PCA — un préalable numérique, pas une option esthétique.
4. **Augmentation** cohérente médicalement (`src/dataset/augmentation.py`) :
   - rotations légères (jusqu'à ±10° dans le script CNN)
   - translations (jusqu'à ±4 px dans le script CNN)
   - variations de luminosité / contraste
   - flou léger
   - **pas** de miroir horizontal (asymétrie cardiaque)
   - **pas** de miroir vertical (jamais cohérent)
5. **Gestion du déséquilibre** : oversampling de la classe minoritaire,
   undersampling de la classe majoritaire, ou calcul de poids de classe.

## Risques d'apprentissage parasite

À documenter qualitativement après inspection des grilles `samples_*.png` :

- présence de **marqueurs hôpital** ou **étiquettes textuelles** récurrentes ?
- présence de **flèches d'annotation** sur certaines images ?
- variation de **cadrage** (image plein corps vs zoom poumons) ?
- présence d'**artefacts métalliques** (pacemaker, électrodes ECG) corrélés à une classe ?

> Si une de ces caractéristiques est corrélée à la classe (par construction
> ou par biais de collecte), un modèle apprendra à la détecter au lieu de la
> pathologie. C'est la principale source de mauvaise généralisation sur ce
> type de dataset.

## Pour aller plus loin

- Notebook complet : [`notebooks/01_eda_pneumonia.ipynb`](../notebooks/01_eda_pneumonia.ipynb)
- Sorties CSV et figures : `notebooks/outputs/01_eda_pneumonia/`
