# ADR-004 — MNIST comme validation intermédiaire du CNN

## Statut
Accepté.

## Contexte
Le CNN du projet est écrit entièrement à la main en numpy : couches convolutives,
pooling, flatten et fully-connected, avec forward et rétropropagation maison
(voir `src/models/cnn.py` et les couches sous `cnn/core/`, par exemple
`cnn/core/convolutional_layer.py`). Une erreur de gradient dans la conv ou le
pooling ne provoque pas forcément un crash : le réseau « apprend » quand même un
peu, la loss descend lentement, et rien ne signale que la backprop est fausse.

Déboguer cette implémentation directement sur `chest_xray` est piégeux. Le
dataset médical est déséquilibré (beaucoup plus de cas PNEUMONIA que NORMAL),
bruité, et les radios se ressemblent. Sur un tel jeu, un modèle au gradient
partiellement faux peut atteindre une accuracy trompeuse en exploitant le
déséquilibre des classes plutôt qu'en apprenant réellement. On ne saurait pas
distinguer « le CNN est correct mais le problème est dur » de « la backprop a un
bug ». Il manque un signal de référence pour valider la mécanique avant de
l'exposer au vrai problème.

## Décision
Faire converger le CNN sur MNIST AVANT de l'appliquer à `chest_xray`. MNIST est
un problème connu, équilibré et propre, où un CNN correct atteint ~99 % et où la
convergence est vérifiable à l'œil sur quelques epochs.

Le point d'entrée est `train_mnist.py` (lecture des fichiers IDX, normalisation
en /255.0, construction du réseau dans `build_network`, entraînement et calcul
d'accuracy sur le jeu de test). L'architecture de validation y est fixée :
deux blocs conv+ReLU+pool (16 filtres 5x5 puis 32 filtres 3x3) suivis de deux
couches fully-connected (128 puis 10), avec `compute_fc_input_size` qui dérive
automatiquement la taille d'entrée du FC pour éviter les erreurs d'arithmétique
de dimensions. Les poids du modèle convergé sont sérialisés dans
`checkpoints/mnist_cnn.json`, qui sert de preuve reproductible que la backprop
conv/pool est correcte. Seul un CNN ayant franchi ce palier est ensuite réutilisé
sur les radios.

## Conséquences
- On gagne confiance dans la correction de la rétropropagation conv/pool : un CNN
  qui atteint ~99 % sur MNIST a forcément des gradients justes.
- `checkpoints/mnist_cnn.json` documente l'état validé et permet de rejouer la
  vérification sans réentraîner.
- Coût : il faut maintenir un dataset MNIST sous `data/mnist/` (fichiers IDX) et
  un script de plus, et payer un entraînement de validation avant chaque
  changement de fond touchant les couches.
- Le code de chargement IDX de `train_mnist.py` est spécifique à MNIST et ne sera
  pas réutilisé tel quel pour `chest_xray` (pipeline d'images distinct).
- Toute régression future dans `cnn/core/` peut être détectée en relançant
  `train_mnist.py` : si l'accuracy chute nettement sous ~99 %, un gradient a cassé.

## Alternatives considérées
- Aller directement sur `chest_xray` : écarté. Un bug de gradient passe inaperçu
  derrière le déséquilibre des classes et le bruit du dataset médical ; on ne
  pourrait pas attribuer une mauvaise accuracy au modèle plutôt qu'aux données.
- Valider uniquement par des tests unitaires de gradient (vérification numérique
  par différences finies) : utile et complémentaire, mais lourd à couvrir
  exhaustivement sur toutes les couches ; MNIST fournit une validation
  end-to-end bon marché et lisible. Les deux approches ne s'excluent pas.
- Utiliser un dataset jouet synthétique : écarté car il ne stresse pas réellement
  les convolutions multi-canaux ni le pooling comme le fait MNIST.
