"""Comparaison des 3 algorithmes via K-Fold stratifiée.

À implémenter dans EPIC 6 (chemin critique). Usage cible :

    python scripts/compare_algos.py --k 5 --seed 42

Le script doit :
1. Charger ``chest_Xray`` complet (train + test concaténés)
2. Pour chaque algo (LR, MLP, CNN) :
   - Lancer K-Fold via ``src.cross_validation.run_cv``
   - Stocker accuracy, recall, F1, AUC moyens ± écart-type
3. Afficher un tableau comparatif final
4. Sauvegarder les résultats dans ``experiments/<timestamp>/comparison.json``
"""

raise NotImplementedError("compare_algos — à implémenter dans EPIC 6")
