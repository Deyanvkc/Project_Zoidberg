"""Genere ``docs/REPORT.html`` a partir des notebooks executes.

Strategie : on assemble un notebook maitre ``notebooks/REPORT.ipynb`` qui
inclut les figures et tableaux des autres notebooks via leur sortie sauvegardee
dans ``notebooks/outputs/``. Puis on convertit en HTML via nbconvert.

Usage :
    python scripts/generate_report.py [--output docs/REPORT.html]

Prerequis :
- Tous les notebooks pertinents (01, 02, 05, 06, 08, 09) executes au moins
  une fois sur le dataset reel
- ``jupyter`` et ``nbconvert`` installes (deja dans apps/api/requirements.txt)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_master_notebook(output_path: Path) -> Path:
    """Genere notebooks/REPORT.ipynb qui agrege les autres notebooks.

    On utilise la directive ``%run`` non — on inclut les figures via Markdown
    avec des chemins relatifs vers ``notebooks/outputs/``.
    """
    import json

    cells = []

    def md(content: str) -> dict:
        return {
            "cell_type": "markdown", "id": str(hash(content) & 0xFFFFFFFF),
            "metadata": {}, "source": content,
        }

    # ============ Resume executif ============
    cells.append(md(
        "# Detection automatique de pneumonie sur radiographies thoraciques\n\n"
        "**Projet T-DEV-810 Zoidberg 2.0** — comparaison from-scratch de plusieurs algorithmes\n\n"
        "## Resume executif\n\n"
        "**Question** : un classifieur peut-il distinguer une radiographie pulmonaire\n"
        "saine d'une radiographie avec pneumonie ?\n\n"
        "**Approches comparees** :\n"
        "1. Regression logistique (LR) — baseline lineaire\n"
        "2. MLP — reseau dense a 1 couche cachee, sigmoid ou ReLU\n"
        "3. CNN — reseau convolutif from-scratch\n"
        "4. CNN multi-class flat (NORMAL / VIRUS / BACTERIA)\n"
        "5. Cascade hierarchique (binaire puis sous-type)\n\n"
        "**Resultat principal** : les chiffres consolides sont produits par\n"
        "`scripts/compare_algos.py` et presentes dans le notebook 08. Les runs\n"
        "finaux doivent etre interpretes en priorite avec le recall PNEUMONIA,\n"
        "le F1 macro, la ROC-AUC et l'Average Precision, pas avec l'accuracy seule.\n\n"
        "**Recommandation** : retenir le modele qui maximise le rappel PNEUMONIA\n"
        "a niveau de faux positifs acceptable, puis verifier une seule fois ses\n"
        "performances sur le test set officiel. Le raisonnement complet est\n"
        "documente dans `docs/METRICS.md`."
    ))

    # ============ Probleme medical ============
    cells.append(md(
        "## 1. Le probleme medical\n\n"
        "La pneumonie est une infection pulmonaire courante. Le diagnostic\n"
        "repose en grande partie sur la lecture de radiographies thoraciques\n"
        "par un radiologue. L'enjeu d'un classifieur automatique :\n\n"
        "- **Pre-screening** dans les zones a faible densite medicale\n"
        "- **Hierarchisation** des cas a relire en priorite\n"
        "- **Garde-fou** : un faux negatif (rate d'une vraie pneumonie) coute\n"
        "  beaucoup plus cher qu'un faux positif. La metrique **recall PNEUMONIA**\n"
        "  prime donc sur l'accuracy."
    ))

    # ============ Dataset ============
    cells.append(md(
        "## 2. Le dataset\n\n"
        "**Source** : Kaggle Chest X-Ray Pneumonia (Kermany et al., 2018) — CC BY 4.0.\n\n"
        "**Volume** :\n\n"
        "| Split | NORMAL | PNEUMONIA | Total |\n"
        "|---|---|---|---|\n"
        "| train | 1 341 | 3 875 | 5 216 |\n"
        "| test  | 234   | 390   | 624   |\n"
        "| val   | 8     | 8     | 16    |\n\n"
        "**Desequilibre marque** : 74 % PNEUMONIA dans le train -> majority\n"
        "baseline d'accuracy = 74 %. L'accuracy seule ne suffit pas.\n\n"
        "**Sous-types** : `*_virus_*.jpeg` et `*_bacteria_*.jpeg` permettent un\n"
        "classifieur a 3 classes ou hierarchique.\n\n"
        "Voir notebook 01 (EDA) pour les histogrammes de resolution, distribution\n"
        "d'intensite, et detection de fichiers corrompus."
    ))

    # ============ Methodologie ============
    cells.append(md(
        "## 3. Methodologie\n\n"
        "**Preprocessing** : niveaux de gris, resize 64x64, normalisation /255.\n\n"
        "**Augmentation** (notebook 02) : rotation +/-10°, translation +/-5px,\n"
        "brightness, contraste, blur leger. **Pas de miroir** (asymetrie cardiaque).\n\n"
        "**Balancing** (`src/dataset/balancing.py`) : oversample sur le train\n"
        "uniquement (val/test laisses intacts pour rester representatifs).\n\n"
        "**Validation** : K-Fold stratifiee 5 folds (`src/cross_validation.py`).\n\n"
        "**Metriques** (`src/metrics.py`, from-scratch) : accuracy, confusion matrix,\n"
        "precision/recall/F1 par classe + macro/weighted, ROC-AUC, Average Precision.\n"
        "Comparees vs sklearn pour validation. L'interpretation medicale est\n"
        "detaillee dans `docs/METRICS.md`."
    ))

    # ============ Algorithmes ============
    cells.append(md(
        "## 4. Algorithmes implementes\n\n"
        "Tous from-scratch, sans framework de deep learning.\n\n"
        "### 4.1 Regression Logistique\n"
        "Un seul neurone sigmoid : `y = σ(w·x + b)`. Backprop = `(y_pred - y_true)·x`.\n"
        "Voir notebook 03.\n\n"
        "### 4.2 MLP\n"
        "1 couche cachee, sigmoid OU ReLU configurable. Backprop par chain rule.\n"
        "Voir notebook 04.\n\n"
        "### 4.3 CNN\n"
        "5 couches : Conv -> ReLU -> MaxPool x3, puis FC. Backend Python pur ou\n"
        "Numba/CUDA. Voir notebook 05.\n\n"
        "### 4.4 CNN 3-classes flat\n"
        "Meme archi mais output_size=3 et label_mode=\"trinary\". Voir notebook 06.\n\n"
        "### 4.5 Cascade hierarchique\n"
        "Etage 1 : NORMAL vs PNEUMONIA. Etage 2 : VIRUS vs BACTERIA conditionnel.\n"
        "Voir notebook 06."
    ))

    # ============ Resultats ============
    cells.append(md(
        "## 5. Resultats\n\n"
        "Tableau consolide produit par `scripts/compare_algos.py` puis lu par\n"
        "le notebook 08. Le fichier attendu est `report/cv_results.json` et doit\n"
        "contenir les moyennes +/- ecarts-types des metriques par approche.\n\n"
        "Voir le notebook 08 pour les barres groupees mean+/-std, et le notebook 07\n"
        "pour les boxplots de stabilite entre folds."
    ))

    # ============ Limites ============
    cells.append(md(
        "## 6. Limites\n\n"
        "1. **Taille modeste** du dataset (~5 800 images)\n"
        "2. **Population pediatrique** uniquement\n"
        "3. **Source unique** (un hopital, biais d'equipement probable)\n"
        "4. **Resolution 64x64** -- choix dicte par le cout de calcul des modeles\n"
        "   non-conv (LR, MLP). Le CNN beneficierait probablement de 128x128+\n"
        "5. **Pas de transfer learning** -- contrainte du projet (from-scratch)\n"
        "6. Voir notebook 09 pour l'analyse des erreurs du meilleur modele"
    ))

    # ============ Conclusions et perspectives ============
    cells.append(md(
        "## 7. Conclusions et perspectives\n\n"
        "**Ce qui marche** :\n"
        "- Pipeline complet from-scratch : loader, augmentation, balancing,\n"
        "  metriques, cross-validation\n"
        "- 4 approches entrainables et comparables sur les memes folds\n"
        "- Format de sauvegarde unifie (`src/persistence.py`)\n"
        "- Dashboard FastAPI/React pour piloter les entrainements en live\n\n"
        "**Ce qui resterait a faire** :\n"
        "- Numba/CUDA stable (depend de Python 3.12, pas 3.13)\n"
        "- Completer les runs avec hyperparameter scan systematique si les\n"
        "  resultats actuels ne discriminent pas suffisamment les modeles\n"
        "- Detection automatique du thorax pour cropper avant resize\n"
        "- Validation sur un dataset adulte externe (generalisation)\n\n"
        "**Pistes futures** :\n"
        "- Transfer learning (au prix de la contrainte from-scratch)\n"
        "- Ensembling (vote majoritaire entre LR / MLP / CNN)\n"
        "- Attention maps pour interpretabilite clinique"
    ))

    # ============ Annexes ============
    cells.append(md(
        "## 8. Annexes\n\n"
        "- **Reproduction** : `docs/INSTALL.md` decrit le setup pas-a-pas.\n"
        "  Tous les scripts d'entrainement acceptent `--seed` (defaut 42).\n"
        "  Les champs a reporter sont listes dans `docs/REPRODUCIBILITY.md`.\n"
        "- **Code source** : `src/` (modules reutilisables) + `scripts/` (CLIs)\n"
        "- **Verification logicielle** : `python -m pytest tests/` si les\n"
        "  dependances de developpement sont installees\n"
        "- **Tracking** : `experiments/runs.csv` (ajout automatique a chaque run)\n"
        "- **Notebooks pedagogiques** : 01 a 09 dans `notebooks/`"
    ))

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="docs/REPORT.html")
    parser.add_argument("--master-notebook", type=str, default="notebooks/REPORT.ipynb",
                        help="Chemin du notebook maitre genere.")
    parser.add_argument("--no-execute", action="store_true",
                        help="Ne pas re-executer le notebook avant la conversion.")
    args = parser.parse_args(argv)

    master_path = _REPO_ROOT / args.master_notebook
    output_html = _REPO_ROOT / args.output
    output_html.parent.mkdir(parents=True, exist_ok=True)

    print(f"[step] generation du notebook maitre : {master_path}")
    _build_master_notebook(master_path)

    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "html",
        "--template", "lab",
        "--output", str(output_html.name),
        "--output-dir", str(output_html.parent),
        str(master_path),
    ]
    if not args.no_execute:
        cmd.append("--execute")

    print(f"[step] nbconvert : {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(_REPO_ROOT))
    if result.returncode != 0:
        print(f"[!] nbconvert a echoue (code {result.returncode})")
        sys.exit(result.returncode)

    print(f"\n[done] rapport genere : {output_html}")


if __name__ == "__main__":
    main()
