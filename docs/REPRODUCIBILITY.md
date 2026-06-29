# Reproducibility Checklist

Every final run must be reproducible from the committed code, the Kaggle
dataset, the checkpoint path, and the row written to `experiments/runs.csv`.

## Dependency locking

Trois niveaux, du plus souple au plus strict :

- `pyproject.toml` / `requirements.txt` — contraintes minimales (`>=`).
- `uv.lock` — résolution complète multi-plateforme (`uv sync` rejoue l'environnement à l'identique).
- `requirements.lock` — gel exact (`pip freeze`) de l'environnement de référence
  (Python 3.13, sans numba) ; `pip install -r requirements.lock` pour reproduire au octet près.

> Le rapport `docs/REPORT.html` est **autoportant** (figures intégrées). Pour
> régénérer les figures localement, exécuter d'abord les notebooks 01–12
> (ils peuplent `notebooks/outputs/`, gitignoré), puis `scripts/generate_report.py`.

## Fixed Defaults

Unless a command overrides them, the project defaults are:

| Setting | Default |
|---|---:|
| Seed | `42` |
| Image size | `64` |
| Pneumonia classes | `2` |
| CNN validation ratio | `0.15` from `train/` |
| CNN backend | `python` |
| CNN epochs | `30` |
| CNN learning rate | `0.001` |
| CNN batch size | `16` |
| LR/MLP learning rate | `0.005` |
| LR/MLP batch size | `1` |
| Augmentation | disabled unless `--augment` is passed |
| Balancing | disabled unless `--balance` is passed |

## Logged Per Run

Training scripts append the following fields to `experiments/runs.csv`:

- algorithm and dataset,
- seed,
- epochs,
- learning rate,
- batch size,
- image size,
- train/test limits,
- validation ratio where applicable,
- backend,
- number of classes,
- activation or hidden/map size where applicable,
- augmentation and balancing settings,
- final metrics,
- checkpoint path.

## Final Report Requirements

For every final result table, include the `experiments/runs.csv` row or copy
the same fields into the report. Do not report a metric without the checkpoint
and hyperparameters that produced it.

For the selected best model, document:

- exact command used,
- checkpoint path,
- seed,
- image size,
- train/test limits, if any,
- validation ratio or K-fold setting,
- learning rate, epochs, and batch size,
- augmentation and balancing,
- backend,
- final official test metrics.
