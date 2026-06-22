# Vitesse d'entraînement du CNN — backends

Le CNN *from-scratch* peut tourner sur **quatre** backends, du plus lent au plus
rapide. Tous calculent exactement la même chose (vérifié par tests de parité) —
seule l'implémentation change. Les checkpoints sont **interchangeables** entre
backends (même layout de poids).

## Mesures (architecture 64×64, ce dépôt)

| Backend | Débit (img/s) | vs Python pur | Comment |
|---|---|---|---|
| `python` | ~0.06 | 1× | boucles Python pures (cnn/core) — lisible, lent |
| `numpy` | ~12 | ~200× | vectorisé numpy, 1 image à la fois (cnn/np_backend) |
| **batché float32 (CPU)** | **~80–100** | **~1 500×** | im2col + GEMM, mini-batches (cnn/fast_backend) |
| **GPU (CuPy, batch 256)** | **~7 700** | **~130 000×** | le *même* code sur RTX 3050 |

Concrètement : un run complet (5 216 images × 30 epochs) passe de **~30 jours**
en Python pur à **~20 secondes** sur le GPU.

## D'où vient l'accélération

1. **Vectorisation numpy** (`numpy`) : remplace les 6 boucles imbriquées par des
   `einsum`. ~200×.
2. **im2col + mini-batch float32** (`fast_backend`) : la convolution devient un
   seul gros produit matriciel (GEMM) sur un lot d'images → BLAS multithread
   sature les cœurs CPU. ~6× de plus.
3. **GPU** (`fast_backend` + CuPy) : exactement le même code, mais `xp = cupy` au
   lieu de `numpy`. Les milliers de cœurs CUDA du 3050 écrasent le calcul. ~90×
   de plus encore — mais seulement sur de **gros lots** (les petits lots sont
   dominés par le coût de lancement des kernels).

## Comment l'utiliser

### En ligne de commande (entraînement rapide)

```powershell
# CPU batché (aucune install)
.venv\Scripts\python scripts\train_fast.py --epochs 10 --train-limit 2000 --augment --balance oversample

# GPU (NVIDIA) — voir install ci-dessous
.venv\Scripts\python scripts\train_fast.py --device gpu --epochs 20 --train-limit 5000 --batch-size 128
```

### Dans le dashboard

Le Train tab propose un sélecteur de backend, **GPU (CUDA, fastest)** par
défaut : l'entraînement tourne sur la carte (FastConvNet batché) à ~6 500 img/s,
avec progression **streamée par epoch** (loss + test accuracy en direct). Si
CuPy n'est pas installé, le backend `gpu` **retombe automatiquement sur le CPU
batché**. Les autres options (`numpy`, `python`, `numba`) restent disponibles.

Le checkpoint produit est rechargeable tel quel dans Evaluate / Predict.
`train_fast.py` reste le chemin CLI équivalent (mêmes performances, utile pour
les runs scriptés / longs).

## Le vrai goulot une fois le GPU en place : le décodage des images

À ~5 700 img/s sur GPU, une epoch coûte ~1 s — mais **décoder les 5 216 JPEG**
(PIL : open + niveaux de gris + resize) coûte **~72 s**, soit ~97× une epoch.
Le calcul n'est plus le facteur limitant, l'I/O l'est.

`train_fast.py` met donc en **cache disque** le tenseur décodé
(`data/.cache/*.npz`, clé = tous les paramètres qui changent le contenu). On
paie le décodage **une seule fois** :

| Run (3 epochs, GPU) | Chargement | Total |
|---|---|---|
| à froid (1er) | ~72 s (décodage) | ~83 s |
| **à chaud (cache)** | ~1 s (np.load) | **~7 s** |

`--no-cache` désactive le cache. Le cache vit sous `data/` (gitignored).

## Installer le GPU (CuPy)

Carte NVIDIA + driver récent requis. Pas besoin du CUDA Toolkit système — CuPy
embarque les bibliothèques :

```powershell
.venv\Scripts\pip install "cupy-cuda12x[ctk]"
```

Puis `--device gpu`. Si CuPy est absent, `--device gpu` **retombe
automatiquement sur le CPU** avec un avertissement (pas de crash).

> VRAM : le RTX 3050 (4 Go) gère largement le 64×64 avec des lots de 128–256.
> Pour du 128×128, baisser `--batch-size` si la mémoire sature.
