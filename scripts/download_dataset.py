"""Téléchargement automatisé du dataset Chest X-Ray Pneumonia (Kaggle).

À implémenter dans EPIC 1. Usage cible :

    python scripts/download_dataset.py [--dest data/chest_Xray]

Le script doit :
1. Vérifier si ``data/chest_Xray/`` existe déjà (skip si oui)
2. Télécharger l'archive Kaggle (via ``kaggle`` CLI ou lien direct)
3. Extraire et vérifier la structure attendue ``{train,test,val}/{NORMAL,PNEUMONIA}/``
4. Vérifier le checksum / le nombre d'images attendu
5. Logger un résumé (nombre d'images par classe et par split)
"""

raise NotImplementedError("download_dataset — à implémenter dans EPIC 1")
