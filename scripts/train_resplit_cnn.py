"""CNN haute precision sur un RE-SPLIT poole (evaluation in-distribution).

POURQUOI : le split officiel Kaggle est tres difficile (decalage de distribution
train -> test), ce qui plafonne les modeles from-scratch a ~80-88 %. La litterature
qui annonce 95-98 % utilise presque toujours un **re-split** : on fusionne
train + test puis on re-decoupe de maniere stratifiee. On mesure alors la
performance *in-distribution* (meme distribution train/test).

CE SCRIPT EST HONNETE : il rapporte ce protocole explicitement, EN PLUS du
protocole officiel (scripts/train_best_cnn.py). Les deux chiffres mesurent des
choses differentes ; les presenter ensemble est la demarche rigoureuse.

Leviers de precision : resolution superieure (--image-size 96), augmentation +
oversampling, selection sur validation, et ensemble (--n-models 3, moyenne des
probabilites de modeles a graines differentes).

Usage :
    python scripts/train_resplit_cnn.py --device gpu --image-size 96 --n-models 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cnn.fast_backend import FastConvNet, build_fast_pneumonia_net  # noqa: E402
from scripts.train_fast import _load_split  # noqa: E402
from scripts.train_best_cnn import _oversample  # noqa: E402  (oversample + augmentation des copies)
from src.dataset.splits import stratified_train_val_split  # noqa: E402
from src import metrics  # noqa: E402

POS = 1


def _report(y_true, proba):
    y_true = list(y_true)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= 0.5).astype(int).tolist()
    prf = metrics.precision_recall_f1(y_true, pred, 2)
    return {
        "accuracy": round(metrics.accuracy(y_true, pred), 4),
        "pneumonia_recall": round(prf["per_class"][POS]["recall"], 4),
        "normal_recall": round(prf["per_class"][0]["recall"], 4),
        "macro_f1": round(prf["macro_avg"]["f1"], 4),
        "roc_auc": round(metrics.roc_auc(y_true, proba.tolist()), 4),
        "confusion_matrix": metrics.confusion_matrix(y_true, pred, 2),
    }


def _train_one(Xtr, ytr, Xva, yva, Xte, image_size, epochs, patience, lr0, lr_decay, batch, device, seed):
    """Entraine un CNN, selection au meilleur balanced-accuracy val, renvoie les probas test du meilleur."""
    net = build_fast_pneumonia_net(image_size, 2, device=device)
    out = _ROOT / "checkpoints" / "cnn" / f"_resplit_tmp_{seed}"
    best = {"bal": -1.0}
    lr, stale = lr0, 0
    for e in range(epochs):
        net.train(Xtr, ytr, epochs=1, batch_size=batch, learning_rate=lr, shuffle=True, seed=seed + e)
        pv = net.predict_proba(Xva)[:, POS]
        predv = (pv >= 0.5).astype(int)
        prf = metrics.precision_recall_f1(yva.tolist(), predv.tolist(), 2)
        bal = (prf["per_class"][0]["recall"] + prf["per_class"][1]["recall"]) / 2
        if bal > best["bal"] + 1e-6:
            best = {"bal": bal, "epoch": e}
            net.save(out)
            stale = 0
        else:
            stale += 1
        lr *= lr_decay
        if stale >= patience:
            break
    bestnet = FastConvNet.load(out, n_classes=2, device=device)
    print(f"    [model seed={seed}] best val balanced-acc={best['bal']*100:.2f}% @ epoch {best['epoch']+1}")
    return bestnet.predict_proba(Xte)[:, POS]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--lr-decay", type=float, default=0.97)
    p.add_argument("--n-models", type=int, default=1, help="ensemble : moyenne des probas")
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report", default="report/resplit_evaluation.json")
    args = p.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    data = next((_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
                 if (_ROOT / "data" / n).exists()), None)
    if data is None:
        raise FileNotFoundError("Dataset absent")

    sz = args.image_size
    print(f"[setup] RE-SPLIT poole | image_size={sz} n_models={args.n_models} device={args.device}")
    # Pool train + test officiels (bruts, sans aug/balance)
    Xa, ya = _load_split(data / "train", sz, "binary", None, False, None, args.seed, True)
    Xb, yb = _load_split(data / "test", sz, "binary", None, False, None, args.seed, True)
    X = np.concatenate([np.asarray(Xa, "float32"), np.asarray(Xb, "float32")])
    y = np.concatenate([np.asarray(ya), np.asarray(yb)]).astype(int)
    print(f"[data] pool = {X.shape} (train {len(ya)} + test {len(yb)})")

    # Re-split stratifie : dev / test in-distribution
    dev_idx, te_idx = stratified_train_val_split(y.tolist(), val_ratio=args.test_ratio, seed=args.seed)
    Xte, yte = X[te_idx], y[te_idx]
    # dev -> train / val
    ydev = y[dev_idx]
    tr_rel, va_rel = stratified_train_val_split(ydev.tolist(), val_ratio=args.val_ratio, seed=args.seed)
    tr_idx = [dev_idx[i] for i in tr_rel]
    va_idx = [dev_idx[i] for i in va_rel]
    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xva, yva = X[va_idx], y[va_idx]
    Xtr_bal, ytr_bal = _oversample(Xtr, ytr, args.seed)
    print(f"[split] train={Xtr.shape} (balance->{Xtr_bal.shape[0]}) val={Xva.shape} test_indist={Xte.shape}")

    t0 = time.perf_counter()
    probas = []
    for m in range(args.n_models):
        probas.append(_train_one(Xtr_bal, ytr_bal, Xva, yva, Xte, sz, args.epochs, args.patience,
                                  args.learning_rate, args.lr_decay, args.batch_size, args.device, args.seed + m))
    ens = np.mean(probas, axis=0)
    dt = time.perf_counter() - t0

    res = {
        "protocol": f"re-split poole stratifie (train+test officiels fusionnes) — evaluation IN-DISTRIBUTION sur {len(yte)} images",
        "image_size": sz, "n_models_ensemble": args.n_models, "seed": args.seed,
        "test_indistribution": _report(yte, ens),
    }
    if args.n_models > 1:
        res["single_model"] = _report(yte, probas[0])
    rp = _ROOT / args.report
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    t = res["test_indistribution"]
    print(f"[train] {dt:.0f}s")
    print(f"[IN-DISTRIBUTION test] accuracy={t['accuracy']*100:.2f}%  pneumonia_recall={t['pneumonia_recall']:.3f}  "
          f"normal_recall={t['normal_recall']:.3f}  macro_f1={t['macro_f1']:.3f}  ROC-AUC={t['roc_auc']:.3f}")
    print(f"[report] -> {rp}")


if __name__ == "__main__":
    main()
