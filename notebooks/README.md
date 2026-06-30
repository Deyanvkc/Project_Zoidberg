# Notebooks — cœur du livrable

> Les notebooks sont le **livrable principal** côté ML. Les 12 notebooks
> 01–12 sont **exécutés de bout en bout avec leurs sorties committées**
> (figures intégrées en base64 dans le `.ipynb`), plus un notebook de synthèse
> `REPORT.ipynb` exporté en `docs/REPORT.html` et `docs/SYNTHESIS.pdf`.

## Liste des notebooks

| Notebook | Sujet | Statut |
|---|---|---|
| `01_eda_pneumonia.ipynb` | Exploration du dataset (déséquilibre, résolutions, intensités) | ✅ exécuté |
| `02_data_augmentation.ipynb` | Augmentations médicalement sûres (train uniquement) | ✅ exécuté |
| `03_baseline_lr.ipynb` | Régression logistique (accuracy 0.79, ROC-AUC 0.93) | ✅ exécuté |
| `04_mlp.ipynb` | MLP — effet activation + PCA (92,6 % de variance sur 100 comp.) | ✅ exécuté |
| `05_cnn.ipynb` | CNN — ablation augmentation / oversampling (74 % → 83 %) | ✅ exécuté |
| `06_hierarchical_models.ipynb` | Cascade NORMAL→VIRUS/BACTERIE vs softmax flat 3 classes | ✅ exécuté |
| `07_cross_validation.ipynb` | K-Fold stratifiée k=5 — stabilité LR / MLP | ✅ exécuté |
| `08_final_comparison.ipynb` | Comparaison finale : CV vs test officiel (LR / MLP / CNN) | ✅ exécuté |
| `09_failure_analysis.ipynb` | Analyse des erreurs du CNN (FP / FN, sous-types) | ✅ exécuté |
| `10_som_clustering.ipynb` | Carte auto-organisatrice (bonus non supervisé) | ✅ exécuté |
| `11_spatial_robustness.ipynb` | Robustesse spatiale du CNN (invariance translation) | ✅ exécuté |
| `12_speed_benchmark.ipynb` | Benchmark de vitesse des backends (python / numpy / GPU) | ✅ exécuté |
| `REPORT.ipynb` | Synthèse → `docs/REPORT.html` + `docs/SYNTHESIS.pdf` | ✅ généré |

État d'exécution constaté dans le dépôt (toutes les cellules de code sont exécutées) :

| Notebook | Cellules code | Exécutées |
|---|---:|---:|
| 01 | 4 | 4 |
| 02 | 3 | 3 |
| 03 | 8 | 8 |
| 04 | 8 | 8 |
| 05 | 4 | 4 |
| 06 | 5 | 5 |
| 07 | 4 | 4 |
| 08 | 4 | 4 |
| 09 | 6 | 6 |
| 10 | 8 | 8 |
| 11 | 7 | 7 |
| 12 | 3 | 3 |

> Les figures sont **intégrées en base64** dans chaque `.ipynb` : elles
> s'affichent dans un clone même si `notebooks/outputs/` est gitignoré.

## Convention

- Chaque notebook **importe depuis `src/`** plutôt que de redéfinir des
  fonctions inline. Les notebooks orchestrent ; le code dur vit dans `src/`.
- Chaque notebook commence par une cellule de contexte qui fixe les seeds
  (`random`, `numpy`), définit les chemins absolus, et charge les données via
  `src.dataset.loader`.
- Chaque notebook se termine par une cellule de **conclusions chiffrées**
  (questions posées → réponses mesurées).

## Régénérer le rapport

```bash
# Rapport HTML autoportant (exécute REPORT.ipynb, figures intégrées)
.venv/Scripts/python scripts/generate_report.py        # -> docs/REPORT.html

# PDF de synthèse (impression headless du HTML)
chrome --headless=new --no-pdf-header-footer \
  --print-to-pdf="docs/SYNTHESIS.pdf" "file:///<chemin-absolu>/docs/REPORT.html"
```

Le CNN de production est entraîné via `scripts/train_best_cnn.py`
(backend GPU CuPy) ; ses métriques honnêtes sont dans `report/final_evaluation.json`.
