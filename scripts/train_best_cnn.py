"""Entraînement CNN « meilleur modèle » — sélection honnête, orientée rappel médical.

Ce script vise le meilleur modèle *défendable devant un jury*, pas le meilleur
chiffre brut. Différences clés avec ``scripts/train_fast.py`` :

1. **Pas de fuite** : un split de VALIDATION stratifié est découpé dans le train
   officiel ; le test officiel n'est JAMAIS utilisé pour choisir le modèle.
2. **Meilleur checkpoint** : on sauvegarde l'epoch au meilleur *rappel PNEUMONIA*
   en validation (départage par accuracy), pas le dernier epoch.
3. **Équilibrage sans fuite** : oversampling + jitter luminosité/contraste
   (augmentations médicalement sûres) appliqués au TRAIN uniquement.
4. **Décroissance du learning rate + early stopping** (patience).
5. **Seuil orienté rappel** : le seuil de décision est réglé sur la validation
   pour viser un rappel cible, puis le modèle est évalué **une seule fois** sur
   le test officiel — au seuil 0.5 et au seuil réglé.
6. Écrit ``report/final_evaluation.json`` (artefact de métriques committable).

Usage :
    python scripts/train_best_cnn.py --device gpu --epochs 40
    python scripts/train_best_cnn.py --device cpu --epochs 20 --target-recall 0.98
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
from src.dataset.splits import stratified_train_val_split  # noqa: E402
from src.dataset.augmentation import aug_brightness, aug_contrast, aug_rotation, aug_zoom  # noqa: E402
from src import metrics  # noqa: E402
from PIL import Image  # noqa: E402

POS = 1  # classe positive = PNEUMONIA


def _to_pil(x):
    """(1, H, W) float [0,1] -> image PIL niveaux de gris."""
    return Image.fromarray(np.clip(x[0] * 255.0, 0, 255).astype("uint8"), mode="L")


def _from_pil(img):
    """Image PIL niveaux de gris -> (1, H, W) float [0,1]."""
    return (np.asarray(img, dtype="float32") / 255.0)[None, :, :]


def _augment_batch(X, seed):
    """Augmentation médicalement sûre des copies suréchantillonnées.

    Rotation légère + zoom + luminosité + contraste (les transformations
    autorisées par le projet). Pas de miroir ni de translation forte :
    l'asymétrie anatomique du thorax doit rester cohérente. Le but est de
    *diversifier* la classe minoritaire (NORMAL) au lieu de dupliquer des
    images identiques, ce qui réduit le surapprentissage sur quelques NORMAL.
    """
    rng = random.Random(seed)
    out = np.empty_like(X)
    for i in range(X.shape[0]):
        img = _to_pil(X[i])
        img = aug_rotation(img, rng, max_angle=8.0)
        img = aug_zoom(img, rng, scale_min=0.92, scale_max=1.08)
        img = aug_brightness(img, rng, factor_range=(0.85, 1.15))
        img = aug_contrast(img, rng, factor_range=(0.85, 1.15))
        out[i] = _from_pil(img)
    return out


def _oversample(X, y, seed):
    """Duplique la classe minoritaire jusqu'à parité, avec augmentation des copies."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.max())
    parts_X, parts_y = [X], [y]
    for cls, cnt in zip(classes, counts):
        if cnt < target:
            idx = np.where(y == cls)[0]
            extra = rng.choice(idx, size=target - int(cnt), replace=True)
            parts_X.append(_augment_batch(X[extra], seed + int(cls)))
            parts_y.append(y[extra])
    Xo = np.concatenate(parts_X).astype("float32")
    yo = np.concatenate(parts_y)
    perm = rng.permutation(len(yo))
    return Xo[perm], yo[perm]


def _pneumonia_recall(y_true, scores, thr):
    pred = (np.asarray(scores) >= thr).astype(int)
    prf = metrics.precision_recall_f1(list(y_true), pred.tolist(), 2)
    return prf["per_class"][POS]["recall"], pred


def _tune_threshold(y_val, scores_val, target_recall):
    """Plus haut seuil atteignant le rappel cible en validation (maximise la précision)."""
    best = 0.0
    for thr in np.linspace(0.0, 1.0, 101):
        rec, _ = _pneumonia_recall(y_val, scores_val, thr)
        if rec >= target_recall:
            best = float(thr)
    return best


def _eval_block(y_true, scores, thr):
    """Bloc de métriques au seuil donné (robuste : ne dépend pas du format de classification_report)."""
    y_true = list(y_true)
    scores = list(scores)
    pred = (np.asarray(scores) >= thr).astype(int).tolist()
    prf = metrics.precision_recall_f1(y_true, pred, 2)
    block = {
        "threshold": float(thr),
        "accuracy": metrics.accuracy(y_true, pred),
        "confusion_matrix": metrics.confusion_matrix(y_true, pred, 2),
        "precision_recall_f1": prf,
        "pneumonia_recall": prf["per_class"][POS]["recall"],
        "pneumonia_precision": prf["per_class"][POS]["precision"],
        "normal_recall": prf["per_class"][0]["recall"],
        "macro_f1": prf["macro_avg"]["f1"],
    }
    try:  # bonus si la signature correspond ; jamais bloquant
        block["classification_report"] = metrics.classification_report(y_true, pred, scores, n_classes=2)
    except Exception as exc:  # noqa: BLE001
        block["classification_report_error"] = str(exc)
    return block


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--lr-decay", type=float, default=0.97)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--target-recall", type=float, default=0.97)
    p.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="checkpoints/cnn/cnn_pneumonia_best")
    p.add_argument("--report", default="report/final_evaluation.json")
    args = p.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    data = next((_ROOT / "data" / n for n in ("chest_Xray", "chest_xray")
                 if (_ROOT / "data" / n).exists()), None)
    if data is None:
        raise FileNotFoundError("Dataset absent — voir docs/INSTALL.md")

    print(f"[setup] device={args.device} image_size={args.image_size} epochs={args.epochs} "
          f"batch={args.batch_size} lr={args.learning_rate} val_ratio={args.val_ratio}")

    # 1) Train officiel BRUT (sans augment / sans balance) -> split stratifié sans fuite
    Xraw, yraw = _load_split(data / "train", args.image_size, "binary", None, False, None, args.seed, True)
    Xte, yte = _load_split(data / "test", args.image_size, "binary", None, False, None, args.seed, True)
    yraw = np.asarray(yraw).astype(int)
    yte = np.asarray(yte).astype(int)

    tr_idx, va_idx = stratified_train_val_split(yraw.tolist(), val_ratio=args.val_ratio, seed=args.seed)
    Xtr, ytr = Xraw[tr_idx], yraw[tr_idx]
    Xva, yva = Xraw[va_idx], yraw[va_idx]

    # 2) Équilibrage sur le TRAIN uniquement
    Xtr_bal, ytr_bal = _oversample(Xtr, ytr, args.seed)
    print(f"[data] raw_train={Xraw.shape} -> train={Xtr.shape} val={Xva.shape} "
          f"balanced_train={Xtr_bal.shape} test={Xte.shape}")
    print(f"[data] val classes: {dict(zip(*[a.tolist() for a in np.unique(yva, return_counts=True)]))}")

    net = build_fast_pneumonia_net(args.image_size, 2, device=args.device)

    best = {"bal": -1.0, "recall": -1.0, "nrecall": -1.0, "acc": -1.0, "epoch": -1}
    stale = 0
    lr = args.learning_rate
    loss_box = {"v": float("nan")}

    def _capture(_epoch, loss, cur_lr):
        loss_box["v"] = loss
        return cur_lr

    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        net.train(Xtr_bal, ytr_bal, epochs=1, batch_size=args.batch_size,
                  learning_rate=lr, shuffle=True, on_epoch_end=_capture, seed=args.seed + epoch)
        scores_va = net.predict_proba(Xva)[:, POS]
        pred_va = (scores_va >= 0.5).astype(int)
        prf_va = metrics.precision_recall_f1(yva.tolist(), pred_va.tolist(), 2)
        rec = prf_va["per_class"][POS]["recall"]
        nrec = prf_va["per_class"][0]["recall"]
        bal = (rec + nrec) / 2.0  # balanced accuracy = moyenne des rappels par classe
        acc = metrics.accuracy(yva.tolist(), pred_va.tolist())
        # Sélection sur la balanced accuracy (anti-biais déséquilibre) ; le rappel
        # PNEUMONIA est récupéré ensuite via le réglage du seuil de décision.
        improved = (bal > best["bal"] + 1e-6) or (abs(bal - best["bal"]) <= 1e-6 and rec > best["recall"])
        tag = ""
        if improved:
            best.update({"bal": float(bal), "recall": float(rec), "nrecall": float(nrec),
                         "acc": float(acc), "epoch": epoch})
            net.save(_ROOT / args.output)
            stale = 0
            tag = "  <- best (saved)"
        else:
            stale += 1
        print(f"[epoch {epoch + 1}/{args.epochs}] loss={loss_box['v']:.4f} lr={lr:.4f} "
              f"val_bal_acc={bal * 100:.2f}% val_recall={rec:.3f} val_nrecall={nrec:.3f}{tag}")
        lr *= args.lr_decay
        if stale >= args.patience:
            print(f"[early-stop] aucune amélioration depuis {args.patience} epochs "
                  f"(meilleur = epoch {best['epoch'] + 1})")
            break

    dt = time.perf_counter() - t0
    print(f"[train] terminé en {dt:.0f}s — meilleur val_bal_acc={best['bal'] * 100:.2f}% "
          f"(recall={best['recall']:.3f}) @ epoch {best['epoch'] + 1}")

    # 3) Recharge le MEILLEUR modèle, règle le seuil sur la val, évalue UNE FOIS sur le test
    bestnet = FastConvNet.load(_ROOT / args.output, n_classes=2, device=args.device)
    scores_va = bestnet.predict_proba(Xva)[:, POS]
    thr = _tune_threshold(yva.tolist(), scores_va, args.target_recall)
    scores_te = bestnet.predict_proba(Xte)[:, POS]

    result = {
        "model": "fast_cnn_64 (from-scratch numpy/cupy)",
        "selection": {
            "policy": "best validation balanced accuracy (mean per-class recall), tie-break PNEUMONIA recall",
            "selected_epoch": best["epoch"] + 1,
            "val_balanced_accuracy_at_selection": best["bal"],
            "val_pneumonia_recall_at_selection": best["recall"],
            "val_normal_recall_at_selection": best["nrecall"],
            "val_accuracy_at_selection": best["acc"],
            "val_ratio": args.val_ratio,
            "split_policy": "stratified_train_val_split sur le train officiel (test réservé)",
        },
        "test_at_threshold_0.5": _eval_block(yte, scores_te, 0.5),
        "test_at_tuned_threshold": _eval_block(yte, scores_te, thr),
        "threshold_independent_test": {
            "roc_auc": metrics.roc_auc(yte.tolist(), scores_te.tolist()),
            "average_precision": metrics.average_precision(yte.tolist(), scores_te.tolist()),
        },
        "tuned_threshold": {"target_recall": args.target_recall, "threshold": thr},
        "hyperparams": {
            "epochs_max": args.epochs, "epochs_ran": best["epoch"] + 1,
            "batch_size": args.batch_size, "lr0": args.learning_rate, "lr_decay": args.lr_decay,
            "image_size": args.image_size, "balance": "oversample+jitter", "seed": args.seed,
            "device": args.device,
        },
        "checkpoint": str(Path(args.output).with_suffix(".json")),
    }
    rp = _ROOT / args.report
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    b05 = result["test_at_threshold_0.5"]
    bt = result["test_at_tuned_threshold"]
    ti = result["threshold_independent_test"]
    print(f"[report] -> {rp}")
    print(f"[test] ROC-AUC={ti['roc_auc']:.3f}  AP={ti['average_precision']:.3f}")
    print(f"[test @0.5]   acc={b05['accuracy'] * 100:.2f}%  pneumonia_recall={b05['pneumonia_recall']:.3f}  "
          f"normal_recall={b05['normal_recall']:.3f}  macro_f1={b05['macro_f1']:.3f}")
    print(f"[test @{thr:.2f}] acc={bt['accuracy'] * 100:.2f}%  pneumonia_recall={bt['pneumonia_recall']:.3f}  "
          f"normal_recall={bt['normal_recall']:.3f}  macro_f1={bt['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
