"""Metriques d'evaluation pour la classification binaire et multi-classes.

Implementation from-scratch (pas de scikit-learn) — coherent avec la
contrainte du projet « tout from-scratch ».

API principale :

    from src.metrics import (
        accuracy, confusion_matrix,
        precision_recall_f1, roc_curve, roc_auc,
        precision_recall_curve, average_precision,
        classification_report,
    )

    # Cas binaire
    y_true  = [0, 1, 1, 0, 1, 0]
    y_pred  = [0, 1, 0, 0, 1, 1]
    y_proba = [0.2, 0.9, 0.4, 0.1, 0.8, 0.6]

    report = classification_report(y_true, y_pred, y_proba=y_proba, n_classes=2)

    # Cas multi-classes
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 2, 2]
    report = classification_report(y_true, y_pred, n_classes=3)

Toutes les fonctions sont stateless et fonctionnent sur des listes ou
sequences indexables. Les sorties sont des dicts ou des tuples — jamais
des objets numpy/pandas — pour rester compatibles avec la sortie JSON
des endpoints API.
"""
from __future__ import annotations

from typing import Sequence


# =====================================================================
# Helpers internes
# =====================================================================

def _check_lengths(*arrays: Sequence) -> None:
    if len(arrays) < 2:
        return
    n = len(arrays[0])
    for a in arrays[1:]:
        if len(a) != n:
            raise ValueError(
                f"Tailles incompatibles : {[len(a) for a in arrays]}"
            )


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den != 0 else 0.0


# =====================================================================
# Accuracy
# =====================================================================

def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Proportion de predictions correctes."""
    _check_lengths(y_true, y_pred)
    if len(y_true) == 0:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


# =====================================================================
# Confusion matrix
# =====================================================================

def confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    n_classes: int,
) -> list[list[int]]:
    """Matrice de confusion (n_classes x n_classes).

    Convention : ``cm[i][j]`` = nombre d'echantillons de **vraie classe i**
    predits comme **classe j**. Donc la diagonale correspond aux predictions
    correctes.
    """
    _check_lengths(y_true, y_pred)
    cm = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        if not (0 <= t < n_classes and 0 <= p < n_classes):
            raise ValueError(
                f"label hors plage : t={t} p={p} n_classes={n_classes}"
            )
        cm[t][p] += 1
    return cm


# =====================================================================
# Precision / Recall / F1
# =====================================================================

def precision_recall_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    n_classes: int,
) -> dict:
    """Calcule precision, recall et F1 par classe + agregations.

    Returns:
        Dict de la forme :
            {
                "per_class": {0: {"precision": .., "recall": .., "f1": .., "support": ..},
                              1: {...}, ...},
                "macro_avg": {"precision": .., "recall": .., "f1": ..},
                "weighted_avg": {"precision": .., "recall": .., "f1": ..},
            }

        ``support`` = nombre d'echantillons reels de cette classe.
    """
    cm = confusion_matrix(y_true, y_pred, n_classes)
    total = sum(sum(row) for row in cm)

    per_class: dict[int, dict] = {}
    for c in range(n_classes):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n_classes) if r != c)
        fn = sum(cm[c][r] for r in range(n_classes) if r != c)
        support = tp + fn
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class[c] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    # Macro = moyenne arithmetique simple
    macro_avg = {
        "precision": sum(per_class[c]["precision"] for c in range(n_classes)) / n_classes,
        "recall":    sum(per_class[c]["recall"]    for c in range(n_classes)) / n_classes,
        "f1":        sum(per_class[c]["f1"]        for c in range(n_classes)) / n_classes,
    }

    # Weighted = pondere par le support de chaque classe
    if total > 0:
        weighted_avg = {
            "precision": sum(per_class[c]["precision"] * per_class[c]["support"] for c in range(n_classes)) / total,
            "recall":    sum(per_class[c]["recall"]    * per_class[c]["support"] for c in range(n_classes)) / total,
            "f1":        sum(per_class[c]["f1"]        * per_class[c]["support"] for c in range(n_classes)) / total,
        }
    else:
        weighted_avg = {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    return {
        "per_class": per_class,
        "macro_avg": macro_avg,
        "weighted_avg": weighted_avg,
    }


# =====================================================================
# ROC curve + AUC
# =====================================================================

def roc_curve(
    y_true: Sequence[int],
    y_proba: Sequence[float],
) -> tuple[list[float], list[float], list[float]]:
    """Courbe ROC pour un probleme binaire.

    Args:
        y_true: labels 0/1.
        y_proba: probabilites de la classe 1.

    Returns:
        (fpr_points, tpr_points, thresholds) — listes de meme longueur.
        Inclus les points (0,0) et (1,1).
    """
    _check_lengths(y_true, y_proba)
    n = len(y_true)
    if n == 0:
        return [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]

    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        # Impossible de calculer une vraie ROC : on retourne la diagonale
        return [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]

    # Trie par proba decroissante
    pairs = sorted(zip(y_proba, y_true), key=lambda x: -x[0])

    fpr_points = [0.0]
    tpr_points = [0.0]
    thresholds = [float("inf")]
    tp = fp = 0
    prev_score: float | None = None
    for score, label in pairs:
        # On accumule les points seulement quand le score change (sinon on
        # cree une marche d'escalier propre meme avec des ties).
        if prev_score is not None and score != prev_score:
            fpr_points.append(fp / n_neg)
            tpr_points.append(tp / n_pos)
            thresholds.append(prev_score)
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score
    fpr_points.append(fp / n_neg)
    tpr_points.append(tp / n_pos)
    thresholds.append(prev_score if prev_score is not None else 0.0)
    return fpr_points, tpr_points, thresholds


def roc_auc(y_true: Sequence[int], y_proba: Sequence[float]) -> float:
    """Aire sous la courbe ROC (methode des trapezes).

    Pour un probleme binaire :
    - 1.0 = separateur parfait
    - 0.5 = aleatoire
    - < 0.5 = pire qu'aleatoire (le score est inverse)

    Renvoie 0.5 si une seule classe est presente (pas de ROC definissable).
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = 0.0
    for i in range(1, len(fpr)):
        auc += (fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) / 2.0
    return float(auc)


# =====================================================================
# Precision-Recall curve + Average Precision
# =====================================================================

def precision_recall_curve(
    y_true: Sequence[int],
    y_proba: Sequence[float],
) -> tuple[list[float], list[float], list[float]]:
    """Courbe Precision-Recall pour un probleme binaire.

    Plus parlante que ROC sur des datasets tres desequilibres : la ROC peut
    apparaitre tres bonne (AUC > 0.9) meme quand la precision sur la classe
    minoritaire est mauvaise.

    Returns:
        (precision_points, recall_points, thresholds)
        Le premier point est (recall=0, precision=1) (convention sklearn).
    """
    _check_lengths(y_true, y_proba)
    n_pos = sum(1 for y in y_true if y == 1)
    if n_pos == 0:
        return [1.0, 1.0], [0.0, 1.0], [float("inf"), 0.0]

    pairs = sorted(zip(y_proba, y_true), key=lambda x: -x[0])

    precisions = []
    recalls = []
    thresholds = []
    tp = fp = 0
    for score, label in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        precisions.append(_safe_div(tp, tp + fp))
        recalls.append(tp / n_pos)
        thresholds.append(score)

    # Convention : premier point = (precision=1, recall=0)
    precisions.insert(0, 1.0)
    recalls.insert(0, 0.0)
    thresholds.insert(0, float("inf"))
    return precisions, recalls, thresholds


def average_precision(y_true: Sequence[int], y_proba: Sequence[float]) -> float:
    """Aire sous la courbe Precision-Recall.

    Plus discriminante que ROC-AUC sur les datasets desequilibres.

    Renvoie 0.0 si aucun positif n'est present (convention sklearn).
    """
    if sum(1 for y in y_true if y == 1) == 0:
        return 0.0
    precisions, recalls, _ = precision_recall_curve(y_true, y_proba)
    ap = 0.0
    for i in range(1, len(recalls)):
        ap += (recalls[i] - recalls[i - 1]) * precisions[i]
    return float(ap)


# =====================================================================
# Rapport synthetique
# =====================================================================

def classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_proba: Sequence[float] | None = None,
    n_classes: int = 2,
    class_names: list[str] | None = None,
) -> dict:
    """Rapport complet, structure pour usage programmatique et affichage.

    Args:
        y_true: labels reels (entiers 0..n_classes-1).
        y_pred: labels predits.
        y_proba: probabilites de la classe positive (binaire) — optionnel.
            Necessaire pour les metriques ROC-AUC et AP.
        n_classes: 2 (binaire) ou 3+ (multi-classes).
        class_names: noms lisibles des classes pour l'affichage. Si None,
            utilise "0", "1", ... .

    Returns:
        Dict structure :
            {
                "accuracy": float,
                "n_samples": int,
                "n_classes": int,
                "confusion_matrix": list[list[int]],
                "per_class": {0: {precision, recall, f1, support}, ...},
                "macro_avg": {precision, recall, f1},
                "weighted_avg": {precision, recall, f1},
                "roc_auc": float | None,         # binaire seulement, si y_proba donne
                "average_precision": float | None,
                "class_names": list[str],
            }
    """
    if class_names is None:
        class_names = [str(i) for i in range(n_classes)]
    if len(class_names) != n_classes:
        raise ValueError(
            f"len(class_names)={len(class_names)} ne correspond pas a n_classes={n_classes}"
        )

    cm = confusion_matrix(y_true, y_pred, n_classes)
    prf = precision_recall_f1(y_true, y_pred, n_classes)
    acc = accuracy(y_true, y_pred)

    auc_value: float | None = None
    ap_value: float | None = None
    if y_proba is not None and n_classes == 2:
        auc_value = roc_auc(y_true, y_proba)
        ap_value = average_precision(y_true, y_proba)

    return {
        "accuracy": acc,
        "n_samples": len(y_true),
        "n_classes": n_classes,
        "confusion_matrix": cm,
        "per_class": prf["per_class"],
        "macro_avg": prf["macro_avg"],
        "weighted_avg": prf["weighted_avg"],
        "roc_auc": auc_value,
        "average_precision": ap_value,
        "class_names": list(class_names),
    }


def format_classification_report(report: dict) -> str:
    """Formatage tableau lisible style sklearn.

    Renvoie une chaine multiligne prete a print(). Utile dans les notebooks
    et les logs CLI.
    """
    class_names = report["class_names"]
    per_class = report["per_class"]
    macro = report["macro_avg"]
    weighted = report["weighted_avg"]

    lines = []
    header = f"{'class':<14} {'precision':>9} {'recall':>9} {'f1':>9} {'support':>9}"
    lines.append(header)
    lines.append("-" * len(header))
    for c in range(report["n_classes"]):
        m = per_class[c]
        lines.append(
            f"{class_names[c]:<14} "
            f"{m['precision']:>9.3f} {m['recall']:>9.3f} {m['f1']:>9.3f} {m['support']:>9d}"
        )
    lines.append("")
    lines.append(
        f"{'accuracy':<14} {'':>9} {'':>9} {report['accuracy']:>9.3f} {report['n_samples']:>9d}"
    )
    lines.append(
        f"{'macro avg':<14} "
        f"{macro['precision']:>9.3f} {macro['recall']:>9.3f} {macro['f1']:>9.3f} "
        f"{report['n_samples']:>9d}"
    )
    lines.append(
        f"{'weighted avg':<14} "
        f"{weighted['precision']:>9.3f} {weighted['recall']:>9.3f} {weighted['f1']:>9.3f} "
        f"{report['n_samples']:>9d}"
    )
    if report.get("roc_auc") is not None:
        lines.append("")
        lines.append(f"ROC-AUC          : {report['roc_auc']:.3f}")
        lines.append(f"Avg precision    : {report['average_precision']:.3f}")
    return "\n".join(lines)
