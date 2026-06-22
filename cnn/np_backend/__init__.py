"""Backend CNN vectorisé numpy — même API et même format que cnn/core/.

Les couches calculent les mêmes convolutions/poolings que le backend Python
pur, mais via numpy (einsum / slicing) au lieu de boucles imbriquées : ~100x
à 1000x plus rapide sur CPU (BLAS multithread), sans GPU ni install.

Les poids ont le **même layout** que cnn/core/ → les checkpoints sont
interchangeables entre les backends ``python`` et ``numpy``.
"""
