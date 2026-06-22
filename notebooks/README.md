# Notebooks — cœur du livrable

> Les notebooks sont le **livrable principal** côté ML. Chacun produit des
> résultats reproductibles présentables au jury.

## Liste des notebooks

| Notebook | Sujet | Statut |
|---|---|---|
| `01_eda_pneumonia.ipynb` | Exploration du dataset | À créer |
| `02_data_augmentation.ipynb` | Augmentations cohérentes médicalement | À créer |
| `03_baseline_lr.ipynb` | Régression logistique de bout en bout | À créer |
| `04_mlp.ipynb` | MLP de bout en bout | À créer |
| `05_cnn.ipynb` | CNN de bout en bout | À créer |
| `06_hierarchical_models.ipynb` | Wrapper deux étages NORMAL → VIRUS/BACTERIE | À créer |
| `07_cross_validation.ipynb` | K-Fold stratifiée sur les 3 algos | À créer |
| `08_final_comparison.ipynb` | Comparaison finale (Accuracy, Recall, F1, AUC) | À créer |
| `09_failure_analysis.ipynb` | Analyse des échecs du meilleur modèle | À créer |

## Convention

- Chaque notebook **importe depuis `src/`** plutôt que de redéfinir des
  fonctions inline. Les notebooks orchestrent ; le code dur vit dans `src/`.
- Chaque notebook commence par une cellule de contexte qui :
  - Fixe les seeds (`random`, `numpy`)
  - Définit les chemins absolus
  - Charge les données via `src.dataset.loader`
- Chaque notebook se termine par une cellule **« Prochaines étapes »**.
