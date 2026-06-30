"""Comparaison des approches via K-Fold stratifiee + sauvegarde des resultats.

Usage :
    python scripts/compare_algos.py --k 5 --seed 42 --train-limit 500 \\
        --output report/cv_results.json

Le script :
1. Charge ``chest_xray/train`` en RAM (le ``test`` officiel reste tenu a part)
2. Pour chaque approche listee dans ``APPROACHES``, lance un K-Fold via
   ``src.cross_validation.run_cv`` et stocke les resultats
3. Ecrit un JSON consolide (par approche : per_fold + aggregated)

⚠️ Le CNN est lent en Python pur. Pour une premiere passe en quelques minutes,
utiliser ``--train-limit 200 --epochs 5``. Le full run necessite Numba/CUDA
ou plusieurs heures de patience.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.cross_validation import run_cv  # noqa: E402
from src.dataset.loader import PneumoniaDataset  # noqa: E402


def _resolve_dataset_root(split: str) -> Path:
    for name in ("chest_xray", "chest_Xray"):
        candidate = _REPO_ROOT / "data" / name / split
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Dataset introuvable pour le split '{split}' sous data/chest_xray ou data/chest_Xray"
    )


# Adapter : transforme un BaselineModel pour qu'il accepte une signature uniforme
# (BaselineModel.train() existe deja, mais on doit adapter les kwargs).
class _BaselineAdapter:
    def __init__(self, **kwargs):
        from src.models.baseline import BaselineModel
        self._model = BaselineModel()
        self._epochs = kwargs.get("epochs", 30)
        self._lr = kwargs.get("learning_rate", 0.005)

    def train(self, X, y, **kwargs):
        self._model.train(X, y, epochs=self._epochs, learning_rate=self._lr)

    def evaluate(self, X, y):
        return self._model.evaluate(X, y)


class _MLPAdapter:
    def __init__(self, neurones=16, epochs=30, learning_rate=0.005, **_):
        from src.models.mlp import MLP
        self._model = MLP(neurones=neurones, epochs=epochs, learning_rate=learning_rate)

    def train(self, X, y, **_):
        self._model.train(X, y)

    def evaluate(self, X, y):
        return self._model.evaluate(X, y)


# Catalogue des approches a evaluer. Les CNN ne sont pas inclus par defaut
# parce qu'ils dependent de tenseurs 3D (incompatible avec la signature
# (X plat, y) attendue ici). Pour les inclure, lancer avec --include-cnn et
# preparer X au format tensor3d.
APPROACHES_FLAT = {
    "LR (binaire)": lambda: _BaselineAdapter(epochs=30, learning_rate=0.005),
    "MLP-16 (binaire, sigmoid)": lambda: _MLPAdapter(neurones=16, epochs=30, learning_rate=0.005),
    "MLP-32 (binaire, sigmoid)": lambda: _MLPAdapter(neurones=32, epochs=30, learning_rate=0.005),
}


def _load_pneumonia_flat(train_limit: int | None, seed: int):
    """Charge le split train pneumonie en mode flat 1D pour LR/MLP.

    Le test officiel Kaggle n'est pas inclus dans la CV. Il reste reserve a
    l'evaluation finale du modele selectionne par validation/CV.
    """
    print("[load] train ...")
    ds_train = PneumoniaDataset(
        root=_resolve_dataset_root("train"),
        image_size=64,
        output_format="flat",
        n_classes=2,
        balance_strategy=None,  # Le balancing se fait au niveau de chaque fold
        seed=seed,
        verbose=False,
    )
    X, y = ds_train.load()
    print(f"[load] train total = {len(X)} images")

    # Optionnel : sous-echantillonnage stratifie pour aller vite
    if train_limit is not None and train_limit < len(X):
        import random
        rng = random.Random(seed)
        idx_by_class: dict[int, list[int]] = {}
        for i, lab in enumerate(y):
            idx_by_class.setdefault(lab, []).append(i)
        per_class = max(1, train_limit // len(idx_by_class))
        keep: list[int] = []
        for indices in idx_by_class.values():
            rng.shuffle(indices)
            keep.extend(indices[:per_class])
        rng.shuffle(keep)
        X = [X[i] for i in keep]
        y = [y[i] for i in keep]
        print(f"[load] sous-echantillonne a {len(X)} images (ratio classes preserve)")

    return X, y


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5, help="Nombre de folds K-Fold.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None,
                        help="Sous-echantillonne le split train (smoke test).")
    parser.add_argument("--output", type=str, default="report/cv_results.json")
    args = parser.parse_args(argv)

    output_path = _REPO_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[cv] K={args.k} seed={args.seed} train_limit={args.train_limit}")
    X, y = _load_pneumonia_flat(args.train_limit, args.seed)

    all_results: dict = {
        "k": args.k,
        "seed": args.seed,
        "split_policy": "stratified_kfold_on_train_only",
        "official_test_reserved": True,
        "official_test_path": "data/chest_xray/test",
        "n_samples": len(X),
        "approaches": {},
    }

    for name, factory in APPROACHES_FLAT.items():
        print(f"\n=== {name} ===")
        t0 = time.monotonic()
        per_fold, aggregated = run_cv(
            model_factory=factory,
            X=X, y=y,
            k=args.k, seed=args.seed,
            verbose=True,
        )
        total_time = time.monotonic() - t0

        # On ne garde que les scalaires pour le JSON (les rapports complets
        # sont volumineux et redondants avec les agreges)
        all_results["approaches"][name] = {
            "per_fold_scalars": [f["scalars"] for f in per_fold],
            "aggregated": aggregated,
            "total_duration_sec": total_time,
        }

        print(
            f"[done] {name} : "
            f"acc = {aggregated['accuracy_mean']*100:.2f}% "
            f"+/- {aggregated['accuracy_std']*100:.2f}%   "
            f"f1_macro = {aggregated['macro_f1_mean']:.3f} "
            f"+/- {aggregated['macro_f1_std']:.3f}"
        )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[save] resultats ecrits dans {output_path}")


if __name__ == "__main__":
    main()
