"""Zoidberg 2.0 — modules réutilisables.

Ce package regroupe le cœur du projet :

- ``src.dataset``           : chargement, augmentation, splits, équilibrage
- ``src.models``            : implémentations from-scratch des 3 algorithmes
- ``src.metrics``           : métriques d'évaluation (accuracy, recall, F1, ROC-AUC...)
- ``src.cross_validation``  : K-Fold stratifiée
- ``src.persistence``       : sauvegarde / chargement unifiée (format_version: 2)
- ``src.viz``               : visualisations (courbes, ROC, matrice de confusion)
"""
