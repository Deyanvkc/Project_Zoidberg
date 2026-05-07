"""Splits stratifiés train / val / test + génération de folds K-Fold.

À implémenter dans EPIC 2 / EPIC 6. API cible :

    from src.dataset.splits import stratified_train_test_split, stratified_k_fold

    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y, test_size=0.2, seed=42)

    for train_idx, test_idx in stratified_k_fold(y, k=5, seed=42):
        ...
"""

raise NotImplementedError("splits — à implémenter dans EPIC 2/6")
