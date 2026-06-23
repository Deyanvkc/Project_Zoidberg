"""Generate ``docs/REPORT.html`` as a self-contained technical report.

The script builds a master notebook at ``notebooks/REPORT.ipynb`` and converts
it with nbconvert. The generated notebook tells the project story and embeds
figures produced by the executed notebooks when they are present.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_master_notebook(output_path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    cells: list = []

    def md(content: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(content))

    def code(content: str) -> None:
        cells.append(nbf.v4.new_code_cell(content))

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
        "        display(Markdown(f'> _(figure absente : `{rel}` - executer le notebook source)_'))"
    )

    md(
        "# Detection automatique de pneumonie sur radiographies thoraciques\n\n"
        "**Projet T-DEV-810 Zoidberg 2.0** - comparaison from-scratch de plusieurs algorithmes.\n\n"
        "## Resume executif\n\n"
        "**Question** : un classifieur peut-il distinguer une radiographie pulmonaire saine "
        "d'une radiographie avec pneumonie, puis separer pneumonie virale et bacterienne ?\n\n"
        "**Approches comparees** : regression logistique, MLP, CNN, CNN 3 classes, "
        "cascade hierarchique, et SOM exploratoire.\n\n"
        "**Decision metrique** : choisir le modele avec un fort recall PNEUMONIA, "
        "puis verifier macro F1, ROC-AUC, Average Precision et matrice de confusion. "
        "Le raisonnement complet est dans `docs/METRICS.md`.\n\n"
        "**Reproductibilite** : chaque resultat final doit pointer vers une ligne "
        "`experiments/runs.csv`, un checkpoint et les hyperparametres listes dans "
        "`docs/REPRODUCIBILITY.md`."
    )

    md(
        "## 1. Probleme medical\n\n"
        "La pneumonie se diagnostique en grande partie sur radiographie thoracique. "
        "Un faux negatif est plus couteux qu'un faux positif : le rappel de la classe "
        "PNEUMONIA est donc prioritaire sur l'accuracy seule."
    )

    md(
        "## 2. Dataset et preprocessing\n\n"
        "**Source** : Kaggle Chest X-Ray Pneumonia (Kermany 2018, CC BY 4.0).\n\n"
        "| Split | NORMAL | PNEUMONIA | Total |\n"
        "|---|---:|---:|---:|\n"
        "| train | 1 341 | 3 875 | 5 216 |\n"
        "| test | 234 | 390 | 624 |\n"
        "| val | 8 | 8 | 16 |\n\n"
        "Le `val/` officiel est trop petit. La validation principale est donc un "
        "split stratifie depuis `train/`, et le test officiel reste reserve au "
        "score final. Details : `docs/DATASET.md`."
    )
    code("show('outputs/01_eda_pneumonia/inventory_bar.png', 'Nombre d images par classe et split')")
    code("show('outputs/01_eda_pneumonia/resolution_histograms.png', 'Distribution des resolutions sources')")
    code("show('outputs/01_eda_pneumonia/intensity_histogram.png', 'Distribution d intensite NORMAL vs PNEUMONIA')")

    md(
        "## 3. Methodologie\n\n"
        "- Preprocessing : niveaux de gris, resize avec conservation du ratio, padding, normalisation /255.\n"
        "- Augmentation : rotation, translation, zoom, luminosite, contraste, blur, bruit. Pas de miroir.\n"
        "- Balancing : oversample, undersample ou class weights sur train seulement.\n"
        "- Validation : train/validation/test + K-fold stratifie.\n"
        "- Metrics : recall, precision, F1, ROC-AUC, Average Precision, confusion matrix."
    )
    code("show('outputs/02_data_augmentation/augmentations_isolated.png', 'Augmentations isolees')")
    code("show('outputs/02_data_augmentation/pipeline_16_variations.png', 'Variations du pipeline complet')")

    md(
        "## 4. Algorithmes\n\n"
        "- Regression logistique : baseline lineaire.\n"
        "- MLP : reseau dense a une couche cachee, sigmoid ou ReLU.\n"
        "- CNN : couches convolution/ReLU/pooling, backend Python, numpy ou numba.\n"
        "- CNN 3 classes : NORMAL / VIRUS / BACTERIA.\n"
        "- Cascade hierarchique : NORMAL vs PNEUMONIA puis VIRUS vs BACTERIA.\n"
        "- SOM : carte de Kohonen pour visualiser la structure des images."
    )

    md(
        "## 5. Resultats attendus\n\n"
        "Le tableau final doit etre produit depuis `report/cv_results.json` et "
        "`experiments/runs.csv`. Il doit comparer le split simple train/test avec "
        "la validation croisee, puis justifier le modele retenu avant une seule "
        "evaluation sur le test officiel."
    )
    code("show('outputs/08_final_comparison/final_metrics_table.png', 'Tableau comparatif final')")
    code("show('outputs/07_cross_validation/cv_boxplots.png', 'Stabilite des folds')")

    md(
        "## 6. Analyse d'erreurs\n\n"
        "Le notebook 09 doit montrer des faux negatifs et faux positifs, puis "
        "discuter les biais possibles : resolution, artefacts, population pediatrique, "
        "source unique et sous-typage virus/bacterie."
    )
    code("show('outputs/09_failure_analysis/false_negatives.png', 'Faux negatifs')")
    code("show('outputs/09_failure_analysis/false_positives.png', 'Faux positifs')")

    md(
        "## 7. Limites et perspectives\n\n"
        "- Dataset modeste, pediatrique et monocentrique.\n"
        "- La resolution d'entree est un compromis cout/detail.\n"
        "- Le CNN from-scratch est couteux ; numpy/numba aident mais ne remplacent pas "
        "une architecture optimisee.\n"
        "- Validation externe et ensembling seraient les prochaines etapes."
    )

    md(
        "## 8. Annexes\n\n"
        "- Installation : `docs/INSTALL.md`.\n"
        "- Metrics : `docs/METRICS.md`.\n"
        "- Reproductibilite : `docs/REPRODUCIBILITY.md`.\n"
        "- Tracking : `experiments/runs.csv`.\n"
        "- Notebooks : `notebooks/`.\n"
        "- Tests logiciels : `python -m pytest tests/` si les dependances de dev sont installees."
    )

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["language_info"] = {"name": "python", "version": "3"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(output_path))
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="docs/REPORT.html")
    parser.add_argument("--master-notebook", default="notebooks/REPORT.ipynb")
    parser.add_argument("--no-execute", action="store_true")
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
        "--output", output_html.name,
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
