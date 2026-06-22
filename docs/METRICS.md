# Métriques & justification du ROC-AUC (issue #26)

> Pourquoi l'accuracy seule ne suffit pas ici, ce que mesure le ROC-AUC, et
> quand le préférer (ou non).

Code from-scratch : [`src/metrics.py`](../src/metrics.py) — comparé à
scikit-learn dans [`tests/test_metrics.py`](../tests/test_metrics.py).

---

## 1. Le problème : accuracy trompeuse sur données déséquilibrées

Le train est à **74 % PNEUMONIA**. Un modèle qui répond *toujours
« PNEUMONIA »* obtient donc **74 % d'accuracy** sans rien apprendre — c'est la
*majority baseline*. L'accuracy récompense ce comportement inutile.

Pire, en contexte médical les erreurs ne sont **pas symétriques** :

- **Faux négatif** (rater une vraie pneumonie) → patient renvoyé chez lui,
  coût potentiellement vital.
- **Faux positif** (alerter à tort) → un examen de plus, coût faible.

On veut donc un **recall PNEUMONIA élevé** d'abord, et des métriques qui voient
la classe minoritaire. D'où le panel complet plutôt qu'un seul chiffre.

---

## 2. Le panel implémenté

| Métrique | Question à laquelle elle répond | Fonction |
|---|---|---|
| Accuracy | % global correct (à manier avec prudence) | `accuracy` |
| Matrice de confusion | qui est confondu avec qui | `confusion_matrix` |
| Precision | parmi les « PNEUMONIA » prédits, combien le sont vraiment | `precision_recall_f1` |
| **Recall** | parmi les vraies PNEUMONIA, combien on en attrape | `precision_recall_f1` |
| F1 | compromis precision/recall (moyenne harmonique) | `precision_recall_f1` |
| macro / weighted avg | agrégation multi-classes | `precision_recall_f1` |
| Courbe ROC + **AUC** | qualité du *classement* sur tous les seuils | `roc_curve`, `roc_auc` |
| Courbe PR + AP | idem mais focalisée sur la classe positive | `precision_recall_curve`, `average_precision` |

`classification_report` agrège tout en un dict (utilisable en JSON par l'API).

---

## 3. Ce que mesure le ROC-AUC

La courbe **ROC** trace, pour **tous les seuils** de décision possibles :

- en abscisse le **taux de faux positifs** : `FPR = FP / (FP + TN)`
- en ordonnée le **taux de vrais positifs** (= recall) : `TPR = TP / (TP + FN)`

L'**AUC** est l'aire sous cette courbe (calculée par trapèzes dans
`roc_auc`). Interprétation probabiliste exacte et très parlante :

> **L'AUC = probabilité qu'un positif tiré au hasard reçoive un score plus
> élevé qu'un négatif tiré au hasard.**

- AUC = 1.0 → séparation parfaite
- AUC = 0.5 → aléatoire (la diagonale)
- AUC < 0.5 → le modèle classe à l'envers

### Pourquoi c'est utile ici

1. **Indépendant du seuil.** L'accuracy fige le seuil à 0.5 ; l'AUC évalue la
   capacité à *ordonner* les cas, qu'on choisisse ensuite un seuil prudent
   (recall ↑) ou strict. On peut régler le seuil après coup selon le coût
   clinique sans ré-entraîner.
2. **Indépendant de la prévalence (du déséquilibre).** FPR et TPR sont des taux
   *par classe* : ajouter des NORMAL ne gonfle pas l'AUC artificiellement,
   contrairement à l'accuracy.
3. **Une seule valeur comparable** entre LR, MLP, CNN, cascade — d'où son usage
   comme colonne pivot du tableau final (notebook 08).

---

## 4. Limites & quand préférer la PR-AUC

Le ROC peut rester **optimiste** quand le négatif est ultra-majoritaire : un
gros `TN` maintient un FPR faible même avec beaucoup de FP en valeur absolue.
Quand on se soucie surtout de la **classe positive rare**, la **courbe
Precision-Recall** et son aire (**Average Precision**, `average_precision`)
sont plus sévères et plus informatives.

**Règle pratique du projet :**

- comparer les modèles → **ROC-AUC** (seuil-indépendant, prévalence-indépendant) ;
- décider du seuil de déploiement → regarder **recall PNEUMONIA** et la
  **courbe PR** ;
- ne jamais conclure sur l'**accuracy seule**.

---

## 5. Vérification

Les implémentations from-scratch sont comparées à scikit-learn (référence) sur
un cas binaire et un cas multi-classes dans `tests/test_metrics.py`, plus des
cas limites (classification triviale, déséquilibre extrême). `pytest
tests/test_metrics.py` doit être vert.
