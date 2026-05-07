"""Métriques d'évaluation pour la classification binaire et multi-classes.

À implémenter dans EPIC 6 (chemin critique).

API cible :

    from src.metrics import accuracy, confusion_matrix, precision_recall_f1, roc_auc, classification_report

    report = classification_report(y_true, y_pred, y_proba=None, n_classes=2)
    # {
    #   "accuracy": 0.85,
    #   "confusion_matrix": [[180, 20], [30, 270]],
    #   "per_class": {0: {"precision": 0.86, "recall": 0.90, "f1": 0.88}, 1: ...},
    #   "macro_avg":    {"precision": 0.85, "recall": 0.85, "f1": 0.85},
    #   "weighted_avg": {"precision": 0.85, "recall": 0.85, "f1": 0.85},
    #   "roc_auc":      0.92,
    # }

Toutes les métriques codées **à la main** (cohérent avec la contrainte from-scratch).
"""

raise NotImplementedError("metrics — à implémenter dans EPIC 6")
