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
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _build_master_notebook(output_path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    cells: list = []

    def md(content: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(content))

    def code(content: str) -> None:
        cells.append(nbf.v4.new_code_cell(content))

    code(
        "import csv\n"
        "import json\n"
        "from pathlib import Path\n"
        "from IPython.display import Image, Markdown, display\n\n"
        "# nbconvert execute le kernel dans notebooks/ : on ancre les chemins\n"
        "# relatifs sur la racine du depot (sinon report/ et notebooks/outputs/ sont introuvables).\n"
        "_BASE = Path.cwd()\n"
        "for _ in range(5):\n"
        "    if (_BASE / 'report').exists() and (_BASE / 'notebooks').exists():\n"
        "        break\n"
        "    _BASE = _BASE.parent\n\n"
        "def _p(rel):\n"
        "    return _BASE / rel\n\n"
        "def load_json(rel):\n"
        "    p = _p(rel)\n"
        "    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None\n\n"
        "def load_runs(rel='experiments/runs.csv'):\n"
        "    p = _p(rel)\n"
        "    if not p.exists():\n"
        "        return []\n"
        "    with p.open(encoding='utf-8') as f:\n"
        "        return list(csv.DictReader(f))\n\n"
        "def show(rel, caption=''):\n"
        "    p = _p(rel)\n"
        "    if p.exists():\n"
        "        display(Image(filename=str(p)))\n"
        "        if caption:\n"
        "            display(Markdown(f'*{caption}*'))\n\n"
        "def md_table(rows, columns):\n"
        "    if not rows:\n"
        "        display(Markdown('_Aucune donnee disponible dans les artefacts partages._'))\n"
        "        return\n"
        "    header = '| ' + ' | '.join(label for _, label in columns) + ' |'\n"
        "    sep = '| ' + ' | '.join('---' for _ in columns) + ' |'\n"
        "    body = []\n"
        "    for row in rows:\n"
        "        body.append('| ' + ' | '.join(str(row.get(key, '-')) for key, _ in columns) + ' |')\n"
        "    display(Markdown('\\n'.join([header, sep, *body])))"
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
        "`docs/REPRODUCIBILITY.md`.\n\n"
        "## Questions traitees\n\n"
        "1. Les methodes from-scratch distinguent-elles correctement NORMAL et PNEUMONIA ?\n"
        "2. La validation croisee donne-t-elle les memes conclusions qu'un simple split train/test ?\n"
        "3. Les sous-types VIRUS et BACTERIA modifient-ils les choix de preparation et d'evaluation ?\n"
        "4. Quel compromis precision / rappel / cout de calcul justifie le modele final ?"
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
    code("show('notebooks/outputs/01_eda_pneumonia/inventory_bar.png', 'Nombre d images par classe et split')")
    code("show('notebooks/outputs/01_eda_pneumonia/resolution_histograms.png', 'Distribution des resolutions sources')")
    code("show('notebooks/outputs/01_eda_pneumonia/intensity_histogram.png', 'Distribution d intensite NORMAL vs PNEUMONIA')")

    md(
        "## 3. Methodologie\n\n"
        "- Preprocessing : niveaux de gris, resize avec conservation du ratio, padding, normalisation /255.\n"
        "- Augmentation dashboard : rotation, luminosite, contraste. Pas de miroir, translation, flou ou bruit.\n"
        "- Balancing : oversample, undersample ou class weights sur train seulement.\n"
        "- Validation : train/validation/test + K-fold stratifie.\n"
        "- Metrics : recall, precision, F1, ROC-AUC, Average Precision, confusion matrix."
    )
    code("show('notebooks/outputs/02_data_augmentation/augmentations_isolated.png', 'Augmentations isolees')")
    code("show('notebooks/outputs/02_data_augmentation/pipeline_16_variations.png', 'Variations du pipeline complet')")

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
        "## 5. Resultats et artefacts partages\n\n"
        "Les resultats ci-dessous proviennent des memes artefacts que le dashboard : "
        "`data/training_registry/results.json` et `report/training_runs/<id>/`. "
        "Chaque entrainement sauvegarde ses stats et sa courbe pour garder une comparaison "
        "coherente entre demo, notebooks et rapport."
    )
    code(
        "rows = load_json('data/training_registry/results.json') or []\n"
        "md_table(rows[:20], [\n"
        "    ('algorithm', 'Algorithme'),\n"
        "    ('backend', 'Backend'),\n"
        "    ('dataset', 'Dataset'),\n"
        "    ('image_size', 'Image'),\n"
        "    ('best_accuracy', 'Best accuracy'),\n"
        "    ('final_loss', 'Loss'),\n"
        "    ('stats_path', 'Stats'),\n"
        "    ('curve_path', 'Courbe'),\n"
        "])"
    )
    code(
        "simple = load_json('report/simple_split_results.json')\n"
        "rows = simple.get('approaches', []) if simple else []\n"
        "md_table(rows, [\n"
        "    ('approche', 'Approche'),\n"
        "    ('accuracy', 'Accuracy'),\n"
        "    ('recall_pneumonia', 'Recall pneumonie'),\n"
        "    ('f1_macro', 'F1 macro'),\n"
        "    ('roc_auc', 'ROC-AUC'),\n"
        "])"
    )
    code(
        "cv = load_json('report/cv_results.json')\n"
        "rows = []\n"
        "if cv:\n"
        "    for name, data in cv.get('approaches', {}).items():\n"
        "        agg = data.get('aggregated', {})\n"
        "        rows.append({\n"
        "            'approche': name,\n"
        "            'accuracy': round(agg.get('accuracy_mean', 0), 4),\n"
        "            'recall_pneumonia': round(agg.get('recall_pneumonia_mean', 0), 4),\n"
        "            'f1_macro': round(agg.get('macro_f1_mean', 0), 4),\n"
        "            'roc_auc': round(agg.get('roc_auc_mean', 0), 4),\n"
        "            'average_precision': round(agg.get('average_precision_mean', 0), 4),\n"
        "        })\n"
        "md_table(rows, [\n"
        "    ('approche', 'Approche'),\n"
        "    ('accuracy', 'Accuracy moyenne'),\n"
        "    ('recall_pneumonia', 'Recall pneumonie'),\n"
        "    ('f1_macro', 'F1 macro'),\n"
        "    ('roc_auc', 'ROC-AUC'),\n"
        "    ('average_precision', 'Average Precision'),\n"
        "])"
    )
    md(
        "### Modele de production et protocoles d'evaluation\n\n"
        "Deux protocoles complementaires (notebook 08). Le **test officiel Kaggle** est "
        "difficile (decalage de distribution) ; le **re-split poole** mesure la performance "
        "*in-distribution* (train+test fusionnes puis re-decoupes), comme dans la litterature "
        "qui annonce 95-98 %. Les deux sont rapportes honnetement."
    )
    code(
        "fe = load_json('report/final_evaluation.json')\n"
        "rs = load_json('report/resplit_evaluation.json')\n"
        "rows = []\n"
        "if fe:\n"
        "    b = fe['test_at_threshold_0.5']\n"
        "    rows.append({'protocole': 'CNN — test officiel (seuil 0.5)',\n"
        "                 'accuracy': round(b['accuracy'], 4),\n"
        "                 'recall_pneumonia': round(b['pneumonia_recall'], 3),\n"
        "                 'roc_auc': round(fe['threshold_independent_test']['roc_auc'], 3)})\n"
        "if rs:\n"
        "    t = rs['test_indistribution']\n"
        "    rows.append({'protocole': f\"CNN — re-split in-distribution (ensemble x{rs['n_models_ensemble']}, {rs['image_size']}px)\",\n"
        "                 'accuracy': t['accuracy'],\n"
        "                 'recall_pneumonia': t['pneumonia_recall'],\n"
        "                 'roc_auc': t['roc_auc']})\n"
        "md_table(rows, [('protocole', 'Protocole'), ('accuracy', 'Accuracy'),\n"
        "                ('recall_pneumonia', 'Recall pneumonie'), ('roc_auc', 'ROC-AUC')])"
    )
    code("show('notebooks/outputs/08_final_comparison/compare_metrics.png', 'Comparaison des metriques')")
    code("show('notebooks/outputs/07_cross_validation/boxplots.png', 'Stabilite des folds')")

    md(
        "## 6. Mutations et impact sur le dataset\n\n"
        "Les mutations sont des augmentations d'images appliquees uniquement au "
        "jeu d'entrainement. Elles ne creent pas de nouveaux patients reels : "
        "elles exposent le modele a des variations plausibles d'exposition, "
        "luminosite et contraste. Le jeu de validation et le "
        "test officiel restent non augmentes afin de mesurer la generalisation.\n\n"
        "Transformations retirees/interdites : miroir horizontal, car il inverse "
        "l'asymetrie anatomique du thorax et du coeur ; miroir vertical, car il "
        "produit une radiographie medicalement incoherente ; translation, flou "
        "et bruit, car ils peuvent rendre certaines radios moins lisibles ou "
        "introduire des artefacts non controles dans ce projet."
    )

    md(
        "## Reponses synthetiques aux questions\n\n"
        "**Q1. Detection binaire.** La decision finale doit regarder le recall PNEUMONIA "
        "avant l'accuracy : un faux negatif est plus couteux medicalement.\n\n"
        "**Q2. Cross-validation vs split simple.** Si les moyennes CV divergent fortement "
        "du simple split, on privilegie la conclusion CV pour le choix d'hyperparametres "
        "et on garde le test officiel pour l'evaluation finale unique.\n\n"
        "**Q3. VIRUS vs BACTERIA.** Les sous-types servent a controler la preparation "
        "du train et a analyser les erreurs. En mode binaire, ils restent regroupes "
        "dans PNEUMONIA pour l'entrainement, mais les quotas de preparation peuvent "
        "rester separes.\n\n"
        "**Q4. Choix final.** Le meilleur candidat est celui qui maximise d'abord le "
        "recall PNEUMONIA, puis le F1 macro, puis l'accuracy, avec un temps de calcul "
        "acceptable et un checkpoint sauvegarde."
    )
    code(
        "status = load_json('report/project_status.json')\n"
        "policy = status.get('augmentation_policy', {}) if status else {}\n"
        "rows = [{'autorisee': item} for item in policy.get('autorisees', [])]\n"
        "md_table(rows, [('autorisee', 'Mutations autorisees')])\n"
        "rows = [{'interdite': item} for item in policy.get('interdites', [])]\n"
        "md_table(rows, [('interdite', 'Mutations interdites')])"
    )

    md(
        "## 7. Analyse d'erreurs\n\n"
        "Le notebook 09 doit montrer des faux negatifs et faux positifs, puis "
        "discuter les biais possibles : resolution, artefacts, population pediatrique, "
        "source unique et sous-typage virus/bacterie."
    )
    code("show('notebooks/outputs/09_failure_analysis/false_negatives.png', 'Faux negatifs')")
    code("show('notebooks/outputs/09_failure_analysis/false_positives.png', 'Faux positifs')")

    md(
        "## 8. Limites et perspectives\n\n"
        "- Dataset modeste, pediatrique et monocentrique ; le test officiel presente "
        "un decalage de distribution (d'ou ~83 % vs ~96 % in-distribution).\n"
        "- La resolution d'entree est un compromis cout/detail : passer de 64 a 96 px "
        "et un ensemble de 3 CNN portent l'in-distribution a 96,1 % (`report/resplit_evaluation.json`).\n"
        "- Le CNN from-scratch est couteux ; le backend GPU CuPy (im2col + GEMM) ramene "
        "l'entrainement a ~2 min (Numba vise mais incompatible Python 3.13, cf. ADR-008).\n"
        "- Prochaines etapes : validation externe (autre source), resolution 128 px, "
        "et calibration fine du seuil selon le contexte clinique."
    )

    md(
        "## 9. Annexes\n\n"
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
