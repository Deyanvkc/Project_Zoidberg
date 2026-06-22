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

## Statistiques (à reporter ici après exécution du notebook)

### Volume par split × classe

| Split | NORMAL | PNEUMONIA (VIRUS / BACTERIA) | Total |
|---|---|---|---|
| `train` | _à mesurer_ | _à mesurer_ | _à mesurer_ |
| `val`   | _à mesurer_ | _à mesurer_ | _à mesurer_ |
| `test`  | _à mesurer_ | _à mesurer_ | _à mesurer_ |

Source : `notebooks/outputs/01_eda_pneumonia/inventory.csv`.

### Résolutions

| Classe | width médiane | height médiane | min | max |
|---|---|---|---|---|
| NORMAL    | _à mesurer_ | _à mesurer_ | _à mesurer_ | _à mesurer_ |
| PNEUMONIA | _à mesurer_ | _à mesurer_ | _à mesurer_ | _à mesurer_ |

> Cible actuelle des modèles LR/MLP : 64×64. Si la médiane est largement
> supérieure, tester 128×128 ou 224×224 a du sens — mais coûte beaucoup plus
> en temps de calcul (4× plus de paramètres pour la LR à 128, 16× à 224).

Source : `notebooks/outputs/01_eda_pneumonia/resolution_stats.csv`.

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
2. **Redimensionnement** à 64×64 pour LR/MLP, à confirmer pour le CNN.
3. **Normalisation** par division par 255 → ∈ [0, 1]. À comparer avec mean/std si l'histogramme d'intensité par classe montre un décalage marqué.
4. **Augmentation** cohérente médicalement (à implémenter) :
   - rotations légères (±5°)
   - translations (±5 px)
   - variations de luminosité / contraste
   - **pas** de miroir horizontal (asymétrie cardiaque)
   - **pas** de miroir vertical (jamais cohérent)
5. **Gestion du déséquilibre** : oversampling de la classe minoritaire OU pondération de la BCE.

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
