"""Benchmark de vitesse d'exécution des modèles (issue #42).

Mesure, pour chaque algorithme from-scratch :
- la **latence d'inférence** par image (métrique comparable entre tous) ;
- le **débit d'entraînement** (échantillons/seconde) pour LR / MLP / SOM ;
- un échantillon de coût d'entraînement CNN (le CNN pur-Python est lent :
  on mesure sur quelques images pour donner l'ordre de grandeur).

Le CNN est ~1 000× plus lent que la LR par image : c'est le compromis
*précision vs coût* que documente le rapport. On utilise un checkpoint CNN
existant pour l'inférence (pas besoin de ré-entraîner).

Usage :
    python scripts/benchmark_speed.py [--out experiments/benchmark.csv]

Importable depuis le notebook 12 :
    from scripts.benchmark_speed import run_benchmark
    rows = run_benchmark(REPO_ROOT)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _time_calls(fn, n: int) -> float:
    """Temps moyen d'un appel `fn()` sur `n` répétitions, en millisecondes."""
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000.0


def run_benchmark(
    repo_root: Path,
    n_infer: int = 10,
    n_train: int = 150,
    n_train_cnn: int = 5,
    image_size: int = 64,
) -> list[dict]:
    """Mesure latence/débit de chaque modèle. Retourne une liste de dicts.

    Tolérant aux absences : si le dataset ou le checkpoint CNN manquent, les
    lignes correspondantes sont omises (le benchmark reste utile partiellement).
    """
    from src.dataset.loader import PneumoniaDataset
    from src.dataset.pca import PCA
    from src.models.baseline import BaselineModel
    from src.models.mlp import MLP
    from src.models.som import SelfOrganizingMap

    data = next((repo_root / "data" / n for n in ("chest_Xray", "chest_xray")
                 if (repo_root / "data" / n).exists()), None)
    if data is None:
        raise FileNotFoundError("Dataset absent — voir docs/INSTALL.md")

    rows: list[dict] = []

    # --- Données plates (LR / MLP / SOM) -------------------------------
    # On charge le test set (624 images, plus rapide à décoder que train+oversample) :
    # un benchmark de *débit* ne dépend pas du volume total.
    ds_flat = PneumoniaDataset(root=data / "test", image_size=image_size,
                               output_format="flat", n_classes=2, seed=42, verbose=False)
    Xf, yf = ds_flat.load()
    import random as _r; _r.seed(42)
    idx = _r.sample(range(len(Xf)), min(n_train, len(Xf)))
    Xt = [Xf[i] for i in idx]; yt = [yf[i] for i in idx]
    x_infer = Xt[0]

    # LR
    lr = BaselineModel()
    t0 = time.perf_counter(); lr.train(Xt, yt, epochs=3, learning_rate=0.01)
    lr_train = time.perf_counter() - t0
    rows.append({"model": "LR (régression logistique)",
                 "train_samples": len(Xt), "train_sec": round(lr_train, 2),
                 "train_throughput_img_s": round(len(Xt) * 3 / lr_train, 1),
                 "infer_ms_per_image": round(_time_calls(lambda: lr.predict(x_infer), 50), 4)})

    # MLP
    mlp = MLP(neurones=16, epochs=3, learning_rate=0.01)
    t0 = time.perf_counter(); mlp.train(Xt, yt)
    mlp_train = time.perf_counter() - t0
    rows.append({"model": "MLP (1 couche cachée)",
                 "train_samples": len(Xt), "train_sec": round(mlp_train, 2),
                 "train_throughput_img_s": round(len(Xt) * 3 / mlp_train, 1),
                 "infer_ms_per_image": round(_time_calls(lambda: mlp.predict_proba(x_infer), 50), 4)})

    # SOM (sur features PCA-50)
    pca = PCA(n_components=50)
    Xred = pca.fit_transform(Xt)
    som = SelfOrganizingMap(10, 10, input_dim=50, seed=42)
    t0 = time.perf_counter(); som.train(Xred, n_epochs=5)
    som_train = time.perf_counter() - t0
    xr = Xred[0]
    rows.append({"model": "SOM (Kohonen, PCA-50)",
                 "train_samples": len(Xt), "train_sec": round(som_train, 2),
                 "train_throughput_img_s": round(len(Xt) * 5 / som_train, 1),
                 "infer_ms_per_image": round(_time_calls(lambda: som.bmu(xr), 50), 4)})

    # --- CNN -----------------------------------------------------------
    ckpt = next((repo_root / "checkpoints" / "cnn" / n for n in
                 ("api_pneumonia_test.json", "cnn_smoke.json")
                 if (repo_root / "checkpoints" / "cnn" / n).exists()), None)
    if ckpt is not None:
        from model_io import load_model
        net = load_model(ckpt)
        ds3d = PneumoniaDataset(root=data / "test", image_size=image_size,
                                output_format="tensor3d", n_classes=2, seed=42, verbose=False)
        imgs = [ds3d[i][0] for i in range(n_infer)]
        # Le CNN est multi-classes : labels en one-hot ([1,0]=NORMAL, [0,1]=PNEUMONIA)
        labs_oh = [[1.0, 0.0] if ds3d[i][1] == 0 else [0.0, 1.0] for i in range(n_train_cnn)]
        infer_ms = _time_calls(lambda: net.predict(imgs[0]), max(3, n_infer // 2))
        # Coût d'entraînement : 1 epoch sur n_train_cnn images
        t0 = time.perf_counter()
        net.train(imgs[:n_train_cnn], labs_oh, epochs=1, learning_rate=0.001)
        cnn_train = time.perf_counter() - t0
        rows.append({"model": "CNN (5 couches, pur-Python)",
                     "train_samples": n_train_cnn, "train_sec": round(cnn_train, 2),
                     "train_throughput_img_s": round(n_train_cnn / cnn_train, 2),
                     "infer_ms_per_image": round(infer_ms, 2)})

    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="experiments/benchmark.csv")
    args = parser.parse_args(argv)

    rows = run_benchmark(_REPO_ROOT)

    print(f"\n{'modèle':<32} {'infer ms/img':>12} {'train img/s':>12}")
    print("-" * 58)
    for r in rows:
        print(f"{r['model']:<32} {r['infer_ms_per_image']:>12} {r['train_throughput_img_s']:>12}")

    out = _REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n[done] CSV -> {out}")


if __name__ == "__main__":
    main()
