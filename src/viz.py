"""Helpers de visualisation matplotlib.

Toutes les fonctions :
- acceptent un ``ax`` optionnel pour s'inserer dans une grille existante
- renvoient le ``Axes`` (ou ``Figure`` si aucun ax fourni) pour chainage
- evitent de configurer le style global (le notebook le fait via seaborn)

API :

    from src.viz import (
        plot_confusion_matrix,
        plot_roc_curve,
        plot_pr_curve,
        plot_training_curves,
    )

    plot_confusion_matrix(cm, class_names=["NORMAL", "PNEUMONIA"])
    plot_roc_curve(y_true, y_proba, label="CNN")
    plot_pr_curve(y_true, y_proba, label="CNN")
    plot_training_curves({"epoch_losses": [...], "epoch_accuracies": [...]})
"""
from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.metrics import precision_recall_curve, roc_curve


# =====================================================================
# Confusion matrix
# =====================================================================

def plot_confusion_matrix(
    cm: list[list[int]],
    class_names: list[str] | None = None,
    normalize: bool = False,
    ax: plt.Axes | None = None,
    cmap: str = "Blues",
    title: str | None = None,
) -> plt.Axes:
    """Heatmap de la matrice de confusion avec annotations.

    Args:
        cm: matrice n x n produite par ``src.metrics.confusion_matrix``.
        class_names: noms a afficher sur les axes (defaut : indices).
        normalize: si True, divise chaque ligne par son total (proportions).
        ax: axe matplotlib existant — sinon en cree un.
        cmap: colormap matplotlib.
        title: titre du graphique.
    """
    arr = np.array(cm, dtype=float)
    if normalize:
        row_sums = arr.sum(axis=1, keepdims=True)
        # Eviter division par zero pour les classes absentes
        row_sums[row_sums == 0] = 1.0
        arr = arr / row_sums

    n = arr.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(n)]

    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, n), max(4, n)))

    im = ax.imshow(arr, cmap=cmap)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predit")
    ax.set_ylabel("vrai")
    if title:
        ax.set_title(title)

    # Annotations dans les cellules
    threshold = arr.max() / 2.0
    fmt = ".2f" if normalize else "d"
    for i in range(n):
        for j in range(n):
            value = arr[i, j]
            display_val = value if normalize else int(value)
            ax.text(
                j, i, format(display_val, fmt),
                ha="center", va="center",
                color="white" if value > threshold else "black",
                fontsize=10,
            )

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


# =====================================================================
# Courbe ROC
# =====================================================================

def plot_roc_curve(
    y_true: Sequence[int],
    y_proba: Sequence[float],
    label: str | None = None,
    ax: plt.Axes | None = None,
    show_diagonal: bool = True,
) -> plt.Axes:
    """Trace une courbe ROC. L'AUC est ajoute a la legende."""
    from src.metrics import roc_auc as _roc_auc

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = _roc_auc(y_true, y_proba)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    if show_diagonal:
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.5,
                label="aleatoire (AUC=0.5)")
    legend_label = label if label is not None else "modele"
    ax.plot(fpr, tpr, linewidth=2, label=f"{legend_label} (AUC={auc:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Courbe ROC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    return ax


# =====================================================================
# Courbe Precision-Recall
# =====================================================================

def plot_pr_curve(
    y_true: Sequence[int],
    y_proba: Sequence[float],
    label: str | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Trace une courbe Precision-Recall. L'AP est ajoute a la legende."""
    from src.metrics import average_precision as _ap

    precisions, recalls, _ = precision_recall_curve(y_true, y_proba)
    ap = _ap(y_true, y_proba)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    legend_label = label if label is not None else "modele"
    ax.plot(recalls, precisions, linewidth=2, label=f"{legend_label} (AP={ap:.3f})")

    # Baseline = proportion de positifs (la precision random)
    n_pos = sum(1 for y in y_true if y == 1)
    if len(y_true) > 0:
        baseline = n_pos / len(y_true)
        ax.axhline(baseline, linestyle="--", color="gray", alpha=0.5,
                   label=f"baseline ({baseline:.2f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Courbe Precision-Recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    return ax


# =====================================================================
# Courbes d'entrainement
# =====================================================================

def plot_training_curves(
    history: dict,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Plot loss + accuracy sur deux axes Y partages.

    Args:
        history: dict avec au minimum ``epoch_losses`` et ``epoch_accuracies``
            (typiquement la sortie de ``training_meta`` dans ``_session.json``).
        ax: axe gauche (loss). L'axe droit (accuracy) est cree par twinx.
    """
    losses = list(history.get("epoch_losses", []))
    accuracies = list(history.get("epoch_accuracies", []))

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    epochs = range(1, max(len(losses), len(accuracies)) + 1)

    color_loss = "tab:red"
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss train (mean)", color=color_loss)
    if losses:
        ax.plot(epochs[:len(losses)], losses, color=color_loss, marker="o",
                markersize=4, linewidth=2, label="loss")
    ax.tick_params(axis="y", labelcolor=color_loss)
    ax.grid(alpha=0.3)

    ax_right = None
    if accuracies:
        ax_right = ax.twinx()
        color_acc = "tab:blue"
        ax_right.set_ylabel("Test accuracy", color=color_acc)
        ax_right.plot(epochs[:len(accuracies)], accuracies, color=color_acc,
                      marker="s", markersize=4, linewidth=2, label="accuracy")
        ax_right.tick_params(axis="y", labelcolor=color_acc)
        ax_right.set_ylim(0, 1.05)

    # Legende combinee des deux axes : un twinx cree un axe separe, donc sans
    # fusion des handles la legende de l'accuracy masquerait celle de la loss.
    handles, labels = ax.get_legend_handles_labels()
    if ax_right is not None:
        h2, l2 = ax_right.get_legend_handles_labels()
        handles += h2
        labels += l2
    if handles:
        ax.legend(handles, labels, loc="upper center", ncol=2, framealpha=0.9)

    ax.set_title(title or "Courbes d'entrainement — perte (train) & accuracy (test)")
    return ax


# =====================================================================
# Repartition des classes
# =====================================================================

def plot_class_distribution(
    counts,
    class_names: Sequence[str] | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Diagramme en barres de la repartition des classes (deteste le desequilibre).

    Args:
        counts: dict ``{label: effectif}`` ou sequence d'effectifs indexes par classe.
        class_names: noms lisibles (ex. ["NORMAL", "PNEUMONIA"]).
    """
    if isinstance(counts, dict):
        labels = sorted(counts.keys())
        values = [counts[k] for k in labels]
    else:
        values = list(counts)
        labels = list(range(len(values)))
    names = list(class_names) if class_names is not None else [str(lab) for lab in labels]

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    total = sum(values) or 1
    palette = ["tab:green", "tab:red", "tab:orange", "tab:blue"]
    bars = ax.bar(names, values, color=palette[:len(values)], label="effectif")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value}\n({value / total:.0%})",
                ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Classe")
    ax.set_ylabel("Nombre d'images")
    ax.set_title(title or "Repartition des classes")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.margins(y=0.15)
    return ax


# =====================================================================
# Grille d'exemples d'augmentation
# =====================================================================

def plot_augmentation_grid(
    images,
    titles: Sequence[str] | None = None,
    ncols: int = 4,
    title: str | None = None,
    cmap: str = "gray",
):
    """Grille d'images (ex. variantes d'augmentation d'une meme radio).

    Args:
        images: sequence de tableaux 2D ``(H, W)`` ou ``(1, H, W)``.
    """
    imgs = [np.asarray(im).squeeze() for im in images]
    n = len(imgs)
    ncols = max(1, min(ncols, n))
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(imgs[i], cmap=cmap)
            if titles is not None and i < len(titles):
                ax.set_title(titles[i], fontsize=9)
        ax.axis("off")
    fig.suptitle(title or "Exemples d'augmentation (train uniquement)", fontsize=12)
    fig.tight_layout()
    return fig


# =====================================================================
# Projection PCA 2D
# =====================================================================

def plot_pca_scatter(
    X_2d,
    y,
    class_names: Sequence[str] | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Nuage des deux premieres composantes principales, colore par classe."""
    X_2d = np.asarray(X_2d)
    y = np.asarray(y)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    palette = ["tab:green", "tab:red", "tab:orange", "tab:blue"]
    for i, c in enumerate(sorted(set(y.tolist()))):
        mask = y == c
        name = class_names[c] if class_names is not None and c < len(class_names) else f"classe {c}"
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], s=8, alpha=0.5,
                   color=palette[i % len(palette)], label=name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title or "Projection PCA (2 premieres composantes)")
    ax.legend(loc="best", framealpha=0.9)
    return ax


# =====================================================================
# Courbe de validation (train vs val selon un hyperparametre)
# =====================================================================

def plot_validation_curve(
    param_values,
    train_scores,
    val_scores,
    param_name: str = "hyperparametre",
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Score train vs validation selon un hyperparametre (sur/sous-apprentissage)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(param_values, train_scores, marker="o", linewidth=2, color="tab:blue", label="train")
    ax.plot(param_values, val_scores, marker="s", linewidth=2, color="tab:orange", label="validation")
    ax.set_xlabel(param_name)
    ax.set_ylabel("Score")
    ax.set_title(title or f"Courbe de validation selon {param_name}")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", framealpha=0.9)
    return ax
