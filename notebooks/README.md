# Notebooks — cœur du livrable

> Les notebooks sont le **livrable principal** côté ML. Chacun correspond
> à un EPIC et produit des résultats reproductibles présentables au jury.

## Liste des notebooks

| Notebook | Sujet | EPIC | Statut |
|---|---|---|---|
| `01_eda_pneumonia.ipynb` | Exploration du dataset | EPIC 1 | À créer |
| `02_data_augmentation.ipynb` | Augmentations cohérentes médicalement | EPIC 2 | À créer |
| `03_baseline_lr.ipynb` | Régression logistique de bout en bout | EPIC 7 | À créer |
| `04_mlp.ipynb` | MLP de bout en bout | EPIC 7 | À créer |
| `05_cnn.ipynb` | CNN de bout en bout | EPIC 7 | À créer |
| `06_hierarchical_models.ipynb` | Wrapper deux étages NORMAL → VIRUS/BACTERIE | EPIC 4 | À créer |
| `07_cross_validation.ipynb` | K-Fold stratifiée sur les 3 algos | EPIC 6 | À créer |
| `08_final_comparison.ipynb` | Comparaison finale (Accuracy, Recall, F1, AUC) | EPIC 6 | À créer |
| `09_failure_analysis.ipynb` | Analyse des échecs du meilleur modèle | EPIC 9 | À créer |

## Convention

- Chaque notebook **importe depuis `src/`** plutôt que de redéfinir des
  fonctions inline. Les notebooks orchestrent ; le code dur vit dans `src/`.
- Chaque notebook commence par une cellule de contexte qui :
  - Fixe les seeds (`random`, `numpy`)
  - Définit les chemins absolus
  - Charge les données via `src.dataset.loader`
- Chaque notebook se termine par une cellule **« Prochaines étapes »**.
