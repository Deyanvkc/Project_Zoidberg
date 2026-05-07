"""Tests unitaires des metriques.

Couvre :
- Cas trivial (predicteur parfait, aleatoire, deséquilibre extreme)
- Comparaison ponctuelle vs sklearn (si dispo) sur un cas binaire et un cas
  multi-classes — sinon skip silencieusement.
"""
from __future__ import annotations

import math

import pytest

from src.metrics import (
    accuracy,
    average_precision,
    classification_report,
    confusion_matrix,
    format_classification_report,
    precision_recall_curve,
    precision_recall_f1,
    roc_auc,
    roc_curve,
)


try:
    import sklearn.metrics as skm  # type: ignore
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# =====================================================================
# Cas connus / triviaux
# =====================================================================

class TestAccuracy:
    def test_perfect_predictor(self):
        assert accuracy([0, 1, 0, 1], [0, 1, 0, 1]) == 1.0

    def test_completely_wrong(self):
        assert accuracy([0, 1, 0, 1], [1, 0, 1, 0]) == 0.0

    def test_half_correct(self):
        assert accuracy([0, 1, 0, 1], [0, 1, 1, 0]) == 0.5

    def test_empty_input(self):
        assert accuracy([], []) == 0.0


class TestConfusionMatrix:
    def test_perfect_binary(self):
        cm = confusion_matrix([0, 0, 1, 1], [0, 0, 1, 1], n_classes=2)
        assert cm == [[2, 0], [0, 2]]

    def test_all_false_positives(self):
        cm = confusion_matrix([0, 0, 0, 0], [1, 1, 1, 1], n_classes=2)
        assert cm == [[0, 4], [0, 0]]

    def test_three_classes(self):
        cm = confusion_matrix(
            [0, 1, 2, 0, 1, 2],
            [0, 1, 1, 0, 2, 2],
            n_classes=3,
        )
        # cm[i][j] = nb echantillons de vraie classe i predits comme j
        assert cm == [[2, 0, 0],
                      [0, 1, 1],
                      [0, 1, 1]]

    def test_invalid_label_raises(self):
        with pytest.raises(ValueError):
            confusion_matrix([0, 5], [0, 0], n_classes=2)

    def test_lengths_mismatch(self):
        with pytest.raises(ValueError):
            confusion_matrix([0, 1, 0], [0, 1], n_classes=2)


class TestPrecisionRecallF1:
    def test_perfect_predictor(self):
        result = precision_recall_f1([0, 0, 1, 1], [0, 0, 1, 1], n_classes=2)
        for c in (0, 1):
            assert result["per_class"][c]["precision"] == 1.0
            assert result["per_class"][c]["recall"] == 1.0
            assert result["per_class"][c]["f1"] == 1.0

    def test_imbalanced_majority_baseline(self):
        # 95 NORMAL et 5 PNEUMONIA, le modele predit toujours NORMAL.
        y_true = [0] * 95 + [1] * 5
        y_pred = [0] * 100
        result = precision_recall_f1(y_true, y_pred, n_classes=2)
        # Classe 0 : precision = 95/100 = 0.95, recall = 95/95 = 1.0, f1 ~ 0.974
        assert result["per_class"][0]["precision"] == pytest.approx(0.95)
        assert result["per_class"][0]["recall"] == 1.0
        # Classe 1 : aucun TP donc tout a 0
        assert result["per_class"][1]["precision"] == 0.0
        assert result["per_class"][1]["recall"] == 0.0
        assert result["per_class"][1]["f1"] == 0.0
        # F1 macro tres pejorise vs accuracy = 0.95
        assert result["macro_avg"]["f1"] < 0.5

    def test_macro_vs_weighted_diverge_on_imbalance(self):
        y_true = [0] * 90 + [1] * 10
        y_pred = [0] * 90 + [0] * 10  # rate tout sur la classe 1
        result = precision_recall_f1(y_true, y_pred, n_classes=2)
        # weighted ressemble a l'accuracy classique (favorise la majorite)
        # macro penalise la classe 1 ratee
        assert result["weighted_avg"]["recall"] > result["macro_avg"]["recall"]


# =====================================================================
# ROC + AUC
# =====================================================================

class TestROC:
    def test_perfect_separator_auc_one(self):
        y_true = [0, 0, 0, 1, 1, 1]
        y_proba = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        assert roc_auc(y_true, y_proba) == pytest.approx(1.0)

    def test_random_auc_around_half(self):
        # Score totalement decorrele de la classe -> AUC ~ 0.5
        import random
        rng = random.Random(42)
        y_true = [0] * 50 + [1] * 50
        y_proba = [rng.random() for _ in range(100)]
        # Tolerance large parce qu'on a un seul tirage
        assert 0.3 < roc_auc(y_true, y_proba) < 0.7

    def test_inverted_separator_auc_zero(self):
        y_true = [0, 0, 0, 1, 1, 1]
        y_proba = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]  # scores inverses
        assert roc_auc(y_true, y_proba) == pytest.approx(0.0)

    def test_single_class_returns_half(self):
        # Une seule classe presente -> ROC pas definissable, on retourne 0.5
        assert roc_auc([0, 0, 0, 0], [0.1, 0.5, 0.7, 0.9]) == pytest.approx(0.5)

    def test_roc_curve_endpoints(self):
        fpr, tpr, _ = roc_curve([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.2])
        assert fpr[0] == 0.0 and tpr[0] == 0.0
        assert fpr[-1] == 1.0 and tpr[-1] == 1.0


# =====================================================================
# Precision-Recall + AP
# =====================================================================

class TestAveragePrecision:
    def test_perfect_separator_ap_one(self):
        y_true = [0, 0, 0, 1, 1, 1]
        y_proba = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        assert average_precision(y_true, y_proba) == pytest.approx(1.0)

    def test_no_positives_returns_zero(self):
        # Le test suit la convention sklearn : pas de positifs -> AP = 0
        # Notre implementation retourne 0 aussi (recall reste a 0).
        y_true = [0, 0, 0, 0]
        y_proba = [0.1, 0.5, 0.7, 0.9]
        assert average_precision(y_true, y_proba) == pytest.approx(0.0)


# =====================================================================
# Rapport complet
# =====================================================================

class TestClassificationReport:
    def test_binary_report_with_proba(self):
        y_true = [0, 1, 1, 0, 1, 0, 1, 1, 0, 0]
        y_pred = [0, 1, 0, 0, 1, 1, 1, 1, 0, 0]
        y_proba = [0.1, 0.9, 0.4, 0.2, 0.8, 0.6, 0.7, 0.95, 0.3, 0.15]
        report = classification_report(
            y_true, y_pred, y_proba=y_proba, n_classes=2,
            class_names=["NORMAL", "PNEUMONIA"],
        )
        assert report["n_samples"] == 10
        assert report["n_classes"] == 2
        assert report["accuracy"] == pytest.approx(0.8)
        assert report["roc_auc"] is not None
        assert report["average_precision"] is not None
        assert report["confusion_matrix"] == [[4, 1], [1, 4]]

    def test_multiclass_no_proba(self):
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 1, 0, 2, 2]
        report = classification_report(y_true, y_pred, n_classes=3)
        assert report["n_classes"] == 3
        assert report["roc_auc"] is None  # pas defini en multi-classes
        assert report["average_precision"] is None

    def test_class_names_mismatch_raises(self):
        with pytest.raises(ValueError):
            classification_report([0, 1], [0, 1], n_classes=2,
                                   class_names=["a", "b", "c"])

    def test_format_runs_without_error(self):
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 0, 0]
        y_proba = [0.1, 0.9, 0.4, 0.2]
        report = classification_report(y_true, y_pred, y_proba=y_proba, n_classes=2)
        text = format_classification_report(report)
        assert "precision" in text
        assert "ROC-AUC" in text


# =====================================================================
# Comparaison vs sklearn (skip si non installe)
# =====================================================================

@pytest.mark.skipif(not HAS_SKLEARN, reason="sklearn pas installe")
class TestVsSklearn:
    def test_binary_metrics_match_sklearn(self):
        import random
        rng = random.Random(42)
        y_true = [rng.choice([0, 1]) for _ in range(100)]
        y_pred = [rng.choice([0, 1]) for _ in range(100)]
        y_proba = [rng.random() for _ in range(100)]

        # Accuracy
        assert accuracy(y_true, y_pred) == pytest.approx(skm.accuracy_score(y_true, y_pred))

        # Confusion matrix
        cm_ours = confusion_matrix(y_true, y_pred, n_classes=2)
        cm_sk = skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
        assert cm_ours == cm_sk

        # Precision / Recall / F1 par classe
        prf = precision_recall_f1(y_true, y_pred, n_classes=2)
        sk_prec, sk_rec, sk_f1, _ = skm.precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1], zero_division=0,
        )
        for c in (0, 1):
            assert prf["per_class"][c]["precision"] == pytest.approx(sk_prec[c])
            assert prf["per_class"][c]["recall"] == pytest.approx(sk_rec[c])
            assert prf["per_class"][c]["f1"] == pytest.approx(sk_f1[c])

        # ROC-AUC : tolerance large car notre implementation peut avoir une
        # convention legerement differente sur les ties — mais doit etre proche.
        if 0 < sum(y_true) < len(y_true):
            ours = roc_auc(y_true, y_proba)
            theirs = skm.roc_auc_score(y_true, y_proba)
            assert abs(ours - theirs) < 0.02

    def test_multiclass_metrics_match_sklearn(self):
        import random
        rng = random.Random(43)
        y_true = [rng.choice([0, 1, 2]) for _ in range(100)]
        y_pred = [rng.choice([0, 1, 2]) for _ in range(100)]

        cm_ours = confusion_matrix(y_true, y_pred, n_classes=3)
        cm_sk = skm.confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
        assert cm_ours == cm_sk

        prf = precision_recall_f1(y_true, y_pred, n_classes=3)
        sk_prec, sk_rec, sk_f1, _ = skm.precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2], zero_division=0,
        )
        for c in (0, 1, 2):
            assert prf["per_class"][c]["precision"] == pytest.approx(sk_prec[c])
            assert prf["per_class"][c]["recall"] == pytest.approx(sk_rec[c])
            assert prf["per_class"][c]["f1"] == pytest.approx(sk_f1[c])
