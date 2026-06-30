# ADR-008 — Accélération GPU : Numba/CUDA visé, CuPy opérationnel sur Python 3.13+

## Statut

Accepté — avec une nuance de réalité importante. La décision d'origine (réécrire
les couches en Numba `@cuda.jit`) n'a **pas** abouti sur la machine de
développement ; c'est le backend **CuPy** qui est réellement opérationnel et qui
a servi à entraîner le CNN de production.

## Contexte

La convolution coûte O(N · C_out · C_in · K² · H · W). En Python pur, le CNN
`from-scratch` (`cnn/core`) est impraticable : `docs/PERFORMANCE.md` mesure
~0,06 img/s, soit ~30 jours pour un run complet (5 216 images × 30 epochs). La
vectorisation numpy par image (`cnn/np_backend`) monte à ~12 img/s, ce qui reste
trop lent pour itérer sur l'architecture et les hyperparamètres.

Il fallait donc une accélération matérielle. La cible naturelle, fidèle à
l'esprit `from-scratch` du projet (pas de PyTorch/TF/sklearn pour les modèles),
était de garder nos propres couches et de ne déléguer que l'arithmétique au GPU.

## Décision

Décision initiale : réécrire les cinq couches (`Convolutional`, `Pooling`,
`Flatten`, `ReLU`, `FullyConnected`) en kernels Numba `@cuda.jit` sous
`cnn/numba/`. `numba>=0.60.0` figure encore dans `requirements.txt` (l.9) pour
cet objectif.

Réalité vérifiée sur cette machine : **numba 0.64 n'est pas compatible avec
Python 3.13** ; le paquet est tout simplement absent de l'environnement. Le
chemin Numba n'est donc pas exécutable ici.

Le backend GPU **réellement opérationnel** est donc **CuPy**, via
`cnn/fast_backend.py` : un seul code batché float32, où le module tableau `xp`
est commutable entre `numpy` (CPU) et `cupy` (GPU) — voir `get_xp()`. La
convolution est faite par **im2col + un seul GEMM** (`ConvolutionalLayer.forward`,
`xp.matmul(Wm, cols)`), ce qui sature aussi bien BLAS sur CPU que les cœurs CUDA
sur GPU sans aucune réécriture.

C'est avec **CuPy sur un RTX 3050** que le CNN de production a été entraîné :
~7 700 img/s, ~2 minutes pour 60 epochs early-stoppés (voir
`scripts/train_best_cnn.py` et `report/final_evaluation.json`).

## Conséquences

- **Portée de l'accélération** : le GPU (CuPy) n'accélère que les modèles
  **convolutifs** — le CNN et la cascade hiérarchique (qui empile deux CNN). Les
  autres modèles du projet (régression logistique, MLP, SOM) sont des
  implémentations NumPy/Python légères, exécutées sur **CPU** : le MLP et la
  baseline sont vectorisés NumPy (rapides), la SOM travaille sur des vecteurs
  réduits par PCA (50 dim). Un portage GPU n'y apporterait quasi rien — on place
  l'accélération là où le calcul est lourd (la convolution). Dans le dashboard,
  le sélecteur de moteur est désactivé pour ces trois modèles.
- CuPy n'est **pas** épinglé en dépendance ferme : un wheel CUDA inadapté casse
  l'environnement. Il est documenté comme backend optionnel, à installer
  manuellement (`pip install "cupy-cuda12x[ctk]"`) — voir `requirements.txt`
  (l.26-35) et `docs/PERFORMANCE.md`.
- Le **numpy batché reste le repli CPU portable** (`fast_backend` avec
  `device="cpu"`, ~80–100 img/s) : aucune carte requise, mêmes checkpoints.
- Le layout des poids étant identique à `cnn/core`, les checkpoints restent
  **interchangeables** entre backends (`python`, `numpy`, CPU batché, GPU).
- `get_xp("gpu")` **refuse le repli silencieux** : si CuPy/CUDA est demandé mais
  inutilisable, il lève une erreur explicite plutôt que de consommer la RAM/CPU
  en se faisant passer pour un run GPU.
- Le chemin Numba reste **valable** pour un environnement Python ≤ 3.12 ; il est
  conservé comme cible future, non comme dépendance active.
- Goulot résiduel identifié : à ~7 700 img/s, le décodage des JPEG (PIL) domine
  le temps total ; d'où le cache disque de `scripts/train_fast.py`
  (`data/.cache/*.npz`).

## Alternatives considérées

- **JAX** : excellent pour le GPU, mais ses transformations (`jit`, `grad`,
  `vmap`) rapprochent d'un framework de haut niveau et masquent le calcul
  manuel des gradients — contraire à l'esprit `from-scratch` du projet. Écartée.
- **PyTorch/TensorFlow** : interdits par les contraintes pédagogiques (modèles
  écrits à la main). Écartés d'emblée.
- **Tout garder sur CPU numpy batché** : suffisant pour itérer, mais ~80×
  plus lent que le GPU ; insuffisant pour les balayages d'hyperparamètres.
  Conservé comme repli, pas comme solution principale.
