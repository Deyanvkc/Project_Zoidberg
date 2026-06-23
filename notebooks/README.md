# Notebooks — cœur du livrable

> Les notebooks sont le **livrable principal** côté ML. Chacun produit des
> résultats reproductibles présentables au jury.

## Liste des notebooks

| Notebook | Sujet | Statut |
|---|---|---|
| `01_eda_pneumonia.ipynb` | Exploration du dataset | Créé, sorties partielles présentes |
| `02_data_augmentation.ipynb` | Augmentations cohérentes médicalement | Créé, sorties partielles présentes |
| `03_baseline_lr.ipynb` | Régression logistique de bout en bout | Créé, à exécuter |
| `04_mlp.ipynb` | MLP de bout en bout | Créé, à exécuter |
| `05_cnn.ipynb` | CNN de bout en bout | Créé, à exécuter |
| `06_hierarchical_models.ipynb` | Wrapper deux étages NORMAL → VIRUS/BACTERIE | Créé, sortie minimale seulement |
| `07_cross_validation.ipynb` | K-Fold stratifiée sur les 3 algos | Créé, à exécuter |
| `08_final_comparison.ipynb` | Comparaison finale (Accuracy, Recall, F1, AUC) | Créé, à exécuter |
| `09_failure_analysis.ipynb` | Analyse des échecs du meilleur modèle | Créé, à exécuter |

État d'exécution constaté dans le dépôt :

| Notebook | Code cells | Cellules exécutées | Cellules avec sorties |
|---|---:|---:|---:|
| `01_eda_pneumonia.ipynb` | 17 | 16 | 13 |
| `02_data_augmentation.ipynb` | 9 | 8 | 8 |
| `03_baseline_lr.ipynb` | 8 | 0 | 0 |
| `04_mlp.ipynb` | 8 | 0 | 0 |
| `05_cnn.ipynb` | 4 | 0 | 0 |
| `06_hierarchical_models.ipynb` | 9 | 1 | 1 |
| `07_cross_validation.ipynb` | 4 | 0 | 0 |
| `08_final_comparison.ipynb` | 3 | 0 | 0 |
| `09_failure_analysis.ipynb` | 6 | 0 | 0 |

## Convention

- Chaque notebook **importe depuis `src/`** plutôt que de redéfinir des
  fonctions inline. Les notebooks orchestrent ; le code dur vit dans `src/`.
- Chaque notebook commence par une cellule de contexte qui :
  - Fixe les seeds (`random`, `numpy`)
  - Définit les chemins absolus
  - Charge les données via `src.dataset.loader`
- Chaque notebook se termine par une cellule **« Prochaines étapes »**.
