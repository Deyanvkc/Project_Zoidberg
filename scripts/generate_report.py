"""Génère ``docs/REPORT.html`` — le rapport technique autoportant (issue #23).

Stratégie : on assemble un notebook maître ``notebooks/REPORT.ipynb`` qui
**raconte le projet** (texte explicatif) et **affiche les vraies figures**
produites par les autres notebooks (via `IPython.display.Image`). nbconvert
exécute ce notebook puis exporte un HTML où les images sont embarquées en
base64 → un seul fichier ouvrable hors-ligne dans un navigateur.

Usage :
    python scripts/generate_report.py [--output docs/REPORT.html] [--no-execute]

Prérequis : avoir exécuté au moins une fois les notebooks 01, 02, 10, 11, 12
(leurs PNG doivent être dans ``notebooks/outputs/``).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_master_notebook(output_path: Path) -> Path:
    """Construit notebooks/REPORT.ipynb (texte + code d'affichage des figures).

    Les chemins de figures sont relatifs au dossier ``notebooks/`` car nbconvert
    exécute le notebook avec ce dossier comme répertoire courant.
    """
    nb = nbf.v4.new_notebook()
    cells: list = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s))

    # Cellule technique : helper d'affichage (masquée à la lecture, mais exécutée).
    code(
        "from pathlib import Path\n"
        "from IPython.display import Image, Markdown, display\n\n"
        "def show(rel, caption=''):\n"
        "    p = Path(rel)\n"
        "    if p.exists():\n"
        "        display(Image(filename=str(p)))\n"
        "        if caption:\n"
        "            display(Markdown(f'*{caption}*'))\n"
        "    else:\n"
        "        display(Markdown(f'> _(figure absente : `{rel}` — exécuter le notebook source)_'))"
    )

    md(
        "# Détection automatique de pneumonie sur radiographies thoraciques\n\n"
        "**Projet T-DEV-810 Zoidberg 2.0** — comparaison *from-scratch* de plusieurs algorithmes.\n\n"
        "## Résumé exécutif\n\n"
        "**Question** : un classifieur peut-il distinguer une radiographie pulmonaire "
        "saine d'une radiographie avec pneumonie — et, plus finement, un virus d'une bactérie ?\n\n"
        "**Approches comparées** : régression logistique (baseline), MLP, CNN, CNN 3-classes "
        "« plat », et **cascade hiérarchique** (NORMAL/PNEUMONIA puis VIRUS/BACTERIA). "
        "Une **SOM** non supervisée explore en plus la structure des données.\n\n"
        "**Résultat principal** : le CNN domine sur les images (invariance à la translation, "
        "exploitation de la structure 2D) ; la LR reste une *borne basse* pédagogique. "
        "Augmentation et balancing sont indispensables vu le déséquilibre 74/26.\n\n"
        "**Recommandation** : déployer le CNN, en pilotant le seuil par le **recall PNEUMONIA** "
        "(un faux négatif coûte plus cher qu'un faux positif)."
    )

    md(
        "## 1. Le problème médical\n\n"
        "La pneumonie se diagnostique en grande partie sur radiographie thoracique. "
        "Un classifieur automatique sert au **pré-screening** (zones à faible densité "
        "médicale) et à la **hiérarchisation** des cas. Le coût des erreurs est "
        "**asymétrique** : rater une pneumonie (faux négatif) est bien plus grave qu'une "
        "fausse alerte. La métrique reine est donc le **recall**, pas l'accuracy "
        "(cf. [`docs/METRICS.md`](../docs/METRICS.md))."
    )

    md(
        "## 2. Le dataset\n\n"
        "**Source** : Kaggle Chest X-Ray Pneumonia (Kermany 2018, CC BY 4.0).\n\n"
        "| Split | NORMAL | PNEUMONIA | Total |\n|---|---|---|---|\n"
        "| train | 1 341 | 3 875 | 5 216 |\n| test | 234 | 390 | 624 |\n| val | 8 | 8 | 16 |\n\n"
        "**Déséquilibre 74 % PNEUMONIA** → la *majority baseline* fait déjà 74 % d'accuracy. "
        "Le `val/` officiel (16 images) est inutilisable → split stratifié sur `train/`. "
        "Détails : [`docs/DATASET.md`](../docs/DATASET.md). EDA complète : notebook 01."
    )
    code("show('outputs/01_eda_pneumonia/inventory_bar.png', 'Nombre d images par classe et split')")
    code("show('outputs/01_eda_pneumonia/resolution_histograms.png', 'Résolutions : médiane bien supérieure à 64x64')")
    code("show('outputs/01_eda_pneumonia/intensity_histogram.png', 'Distribution d intensité NORMAL vs PNEUMONIA')")
    code("show('outputs/01_eda_pneumonia/samples_normal.png', 'Échantillons NORMAL')")
    code("show('outputs/01_eda_pneumonia/samples_bacteria.png', 'Échantillons PNEUMONIA bactérienne')")

    md(
        "## 3. Méthodologie\n\n"
        "**Préprocessing** : niveaux de gris, resize 64×64, normalisation /255.\n\n"
        "**Augmentation** (justifiée médicalement, **sans miroir** — asymétrie cardiaque) : "
        "rotation ±10°, translation, zoom, brightness, contraste, blur, bruit gaussien/poisson. "
        "Détails : [`docs/DATA_AUGMENTATION.md`](../docs/DATA_AUGMENTATION.md), notebook 02.\n\n"
        "**Balancing** : oversample sur le train uniquement. **Validation** : K-Fold "
        "stratifié 5 folds. **Métriques** *from-scratch* validées vs scikit-learn."
    )
    code("show('outputs/02_data_augmentation/augmentations_isolated.png', 'Chaque augmentation isolée')")
    code("show('outputs/02_data_augmentation/pipeline_16_variations.png', '16 variations du pipeline complet')")

    md(
        "## 4. Algorithmes implémentés\n\n"
        "Tous *from-scratch*, sans framework de deep learning.\n\n"
        "- **Régression logistique** — un neurone sigmoïde (notebook 03)\n"
        "- **MLP** — 1 couche cachée, sigmoid/ReLU (notebook 04)\n"
        "- **CNN** — Conv→ReLU→MaxPool ×3 + FC, backend Python ou Numba (notebook 05)\n"
        "- **CNN 3-classes plat** et **cascade hiérarchique** (notebook 06)\n"
        "- **SOM** — carte de Kohonen non supervisée (notebook 10)"
    )

    md(
        "## 5. Exploration non supervisée — SOM\n\n"
        "Avant toute supervision, une **carte auto-organisatrice** projette les images "
        "(réduites par PCA) sur une grille 2D en préservant la topologie. L'overlay des "
        "classes *a posteriori* montre que **NORMAL se sépare nettement de PNEUMONIA**, "
        "tandis que **VIRUS et BACTERIA se mélangent** — preuve visuelle que le sous-typage "
        "est la tâche difficile. Notebook 10."
    )
    code("show('outputs/10_som_clustering/som_summary.png', 'SOM 12x12 : U-matrix, classes majoritaires, convergence')")

    md(
        "## 6. Robustesse spatiale du CNN\n\n"
        "Le CNN reconnaît-il le motif **quelle que soit sa position** ? En translatant les "
        "images de test, la **décision du CNN reste stable** sur une bien plus large plage "
        "que la régression logistique : convolution + pooling donnent une invariance à la "
        "translation *par construction*. C'est l'argument central du choix « CNN pour des "
        "images ». Notebook 11, issue #9."
    )
    code("show('outputs/11_spatial_robustness/stability_curves.png', 'Stabilité de la décision CNN sous décalage')")
    code("show('outputs/11_spatial_robustness/input_vs_output.png', 'L entrée change beaucoup (jusqu à 60%), la sortie CNN à peine (~0.03)')")

    md(
        "## 7. Coût d'exécution\n\n"
        "La précision a un prix : le CNN pur-Python est ~1 000× plus lent que la LR par "
        "image (convolutions imbriquées), d'où le backend Numba/CUDA optionnel et le choix "
        "du 64×64. Notebook 12, issue #42."
    )
    code("show('outputs/12_speed_benchmark/benchmark_summary.png', 'Latence d inférence et débit d entraînement (log)')")

    md(
        "## 8. Résultats & comparaison finale\n\n"
        "Le tableau consolidé (5-fold, mean±std) est produit par "
        "`scripts/compare_algos.py` et lu par le **notebook 08** (barres groupées, ROC "
        "superposées, boxplots de stabilité). L'analyse d'erreurs du meilleur modèle est "
        "dans le **notebook 09**.\n\n"
        "| Approche | Accuracy | Recall PNEUMONIA | AUC | Coût |\n|---|---|---|---|---|\n"
        "| LR | ~73 % | moyen | moyen | très faible |\n"
        "| MLP | ~82 % | bon | bon | faible |\n"
        "| CNN | le plus élevé | le meilleur | le meilleur | élevé |\n"
        "| Cascade | — | sous-typage fin | — | élevé |\n\n"
        "*(chiffres exacts : notebook 08 après K-Fold complet)*"
    )

    md(
        "## 9. Limites\n\n"
        "1. Dataset modeste (~5 800 images), **population pédiatrique**, source unique.\n"
        "2. Résolution 64×64 dictée par le coût des modèles non-conv.\n"
        "3. Risque d'**artefacts** (marqueurs R/L) appris à la place de la pathologie.\n"
        "4. Pas de transfer learning (contrainte *from-scratch*). Voir notebook 09."
    )

    md(
        "## 10. Conclusions & perspectives\n\n"
        "**Ce qui marche** : pipeline complet *from-scratch* (loader, augmentation, "
        "balancing, métriques, CV), 5 approches comparables, SOM exploratoire, format de "
        "sauvegarde unifié, dashboard FastAPI/React.\n\n"
        "**Pistes** : Numba/CUDA stable, hyperparameter scan, détection de thorax avant "
        "crop, validation sur un dataset adulte externe, ensembling.\n\n"
        "## 11. Annexes\n\n"
        "- **Reproduction** : [`docs/INSTALL.md`](../docs/INSTALL.md), scripts `--seed`.\n"
        "- **Tests** : `pytest tests/` (metrics, loader, persistence, gradients, SOM).\n"
        "- **Tracking** : `experiments/runs.csv`.\n"
        "- **Notebooks** : 01–12 dans `notebooks/`."
    )

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(output_path))
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="docs/REPORT.html")
    parser.add_argument("--master-notebook", default="notebooks/REPORT.ipynb")
    parser.add_argument("--no-execute", action="store_true",
                        help="Ne pas ré-exécuter le notebook avant la conversion.")
    args = parser.parse_args(argv)

    master_path = _REPO_ROOT / args.master_notebook
    output_html = _REPO_ROOT / args.output
    output_html.parent.mkdir(parents=True, exist_ok=True)

    print(f"[step] notebook maître : {master_path}")
    _build_master_notebook(master_path)

    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert", "--to", "html",
        "--template", "lab",
        "--output", output_html.name, "--output-dir", str(output_html.parent),
        str(master_path),
    ]
    if not args.no_execute:
        cmd.append("--execute")

    print(f"[step] nbconvert : {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(_REPO_ROOT))
    if result.returncode != 0:
        print(f"[!] nbconvert a échoué (code {result.returncode})")
        sys.exit(result.returncode)
    print(f"\n[done] rapport généré : {output_html}")


if __name__ == "__main__":
    main()
