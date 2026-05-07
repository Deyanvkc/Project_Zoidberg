# Récapitulatif du projet — T-DEV-810 Zoidberg 2.0

> Détection de pneumonie sur radiographies thoraciques par comparaison de plusieurs algorithmes de classification implémentés **from scratch**, avec un tableau de bord web pour piloter en temps réel l'entraînement, l'évaluation et la prédiction.

---

## 1. Contexte et cadrage du projet

### 1.1 Objectif pédagogique

Le sujet impose une **mise en compétition** de plusieurs algorithmes de classification supervisée sur le dataset `chest_Xray`, qui contient des radiographies pulmonaires labellisées `NORMAL` ou `PNEUMONIA`. L'enjeu n'est pas seulement de produire *un* classifieur qui marche, mais de mettre en perspective **trois familles d'approches** différentes — un modèle linéaire, un réseau dense, et un réseau convolutif — pour comprendre où chacun excelle et où il décroche.

### 1.2 Contrainte « from scratch »

La règle structurante du projet est l'interdiction de tout framework de deep learning de haut niveau : pas de PyTorch, pas de TensorFlow, pas de Keras, pas de scikit-learn pour les modèles. Chaque opération mathématique est codée à la main — produits scalaires, fonctions d'activation, dérivées, descente de gradient, rétropropagation. Les seules dépendances tolérées sont :

- **Pillow** pour la lecture / le redimensionnement des images
- **Numba + CUDA** uniquement pour l'accélération matérielle (et seulement sur le CNN, là où le coût de calcul justifie le portage GPU)

L'intérêt de cette contrainte est double : forcer la compréhension des mécanismes internes (comprendre `loss.backward()` plutôt que de l'appeler), et produire un code **portable et lisible**, sans dépendances lourdes.

### 1.3 Algorithmes retenus

Trois implémentations sont menées en parallèle, du plus simple au plus complexe :

1. **Régression Logistique** — la baseline. Un seul neurone sigmoïde, descente de gradient stochastique. Sert de point de comparaison pour tous les autres : si un modèle plus complexe ne fait pas mieux que la baseline, son surcoût n'est pas justifié.
2. **MLP — Multi Layer Perceptron** — un réseau dense avec une couche cachée. Démontre l'apport de la non-linéarité pour apprendre des frontières de décision plus riches.
3. **CNN — Convolutional Neural Network** — un réseau convolutif. Démontre l'apport de l'**invariance par translation** : un motif détecté à un endroit de l'image l'est aussi ailleurs, ce qui est crucial sur des radiographies où la position exacte de l'opacité varie d'un patient à l'autre.

---

## 2. Cartographie des branches Git

Le dépôt est organisé en branches thématiques, chacune dédiée à un algorithme ou à une étape d'évolution. Cette segmentation permet de travailler en parallèle sans collision de fichiers.


| Branche                                  | Sujet                                                                                                         | État                                                                                                    |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `main`                                   | Squelette initial du projet (Dockerfile, CI GitHub, notebooks, pipeline scikit-learn / docs Markdown)         | **Obsolète** — abandonné après le pivot vers une implémentation from-scratch. À consolider ou archiver. |
| `baseline/training_pneumonia`            | Régression logistique en POO, pipeline de données et résultats sauvegardés                                    | ✅ Fonctionnelle, ~73 % d'accuracy                                                                       |
| `mlp/training_pneumonia`                 | MLP à une couche cachée en POO, partage les utilitaires de chargement d'images                                | ✅ Fonctionnelle, ~82 % d'accuracy                                                                       |
| `cnn/architecture_setup`                 | Premières couches CNN en Python pur (conv / pool / flatten / FC / ReLU)                                       | Étape historique — base technique du CNN                                                                |
| `cnn/numba`                              | Portage CUDA des cinq couches via les kernels `@cuda.jit` de Numba                                            | Étape historique — accélération GPU                                                                     |
| `cnn/training_pneumonia`                 | Première version du dashboard FastAPI/React + intégration CNN                                                 | Étape historique                                                                                        |
| `cnn/training_dashboard` *(HEAD actuel)* | Version complète : sérialisation `get_config` / `from_config`, mini-batch, multi-pages, contrôle pause/resume | ✅ État de référence pour la suite                                                                       |


> ⚠️ **Point critique** : à ce jour, le **CNN tourne sur le dataset MNIST** (chiffres manuscrits 28×28, 10 classes), parce que c'est le terrain de validation rapide qui permet de vérifier que la backprop, le softmax et la cross-entropy sont correctement implémentés. La baseline et le MLP, eux, attaquent déjà directement les radiographies pneumonie en 64×64 niveaux de gris. La prochaine étape est de **rebrancher le CNN sur `chest_Xray`** une fois sa convergence validée sur MNIST.

---

## 3. Architecture détaillée par algorithme

### 3.1 Régression Logistique — la baseline

**Branche** : `baseline/training_pneumonia`
**Fichiers clés** : `conception/baseline_fs/baseline_model.py`, `trainer.py`, `tester.py`, `conception/utils/data_loader.py`

#### Pipeline de données

La classe `DataLoader` traite chaque image en cinq étapes :

1. **Ouverture** via Pillow et conversion en niveaux de gris (`'L'`) — on supprime la couleur, qui n'apporte rien sur une radiographie monochrome de toute façon
2. **Redimensionnement** à 64×64 pixels — un compromis entre détail conservé et coût de calcul. À 128×128, le vecteur d'entrée passerait à 16 384 features, ce qui rendrait le modèle linéaire ingérable
3. **Aplatissement** (flatten) — la grille 2D devient un vecteur 1D de 4096 valeurs, parce qu'une régression logistique ne sait pas exploiter la structure spatiale
4. **Normalisation** — chaque pixel divisé par 255, donc valeurs ∈ [0, 1]. Cela accélère la convergence et évite que les poids partent dans des amplitudes énormes
5. **Augmentation optionnelle** (`augment=True`) — ajout du miroir horizontal pour doubler virtuellement le dataset. Sur la baseline, l'option n'est pas utilisée par défaut

#### Modèle

La classe `BaselineModel` matérialise un **classifieur linéaire** au sens strict :

- **Paramètres** :
  - `w` — vecteur de 4096 poids, un par pixel, initialisé à zéro
  - `b` — biais scalaire
- **Forward pass (`predict`)** : produit scalaire `Σᵢ xᵢ × wᵢ + b`, puis passage dans la fonction **sigmoïde** `σ(z) = 1 / (1 + e⁻ᶻ)`. La sortie est interprétée comme la probabilité d'appartenir à la classe « pneumonie »
- **Loss** : *Binary Cross Entropy* `L = −[y·log(p) + (1−y)·log(1−p)]`, avec un clipping `min(0.9999, max(0.0001, p))` pour éviter les `log(0)` qui feraient diverger la perte
- **Optimisation** : *Stochastic Gradient Descent* — une mise à jour des poids par image, sans batching. C'est le plus simple à coder, mais c'est aussi très bruité ; un mini-batch lisserait les updates
  - Mise à jour du biais : `b ← b − η × erreur` où `erreur = ŷ − y`
  - Mise à jour des poids : `wᵢ ← wᵢ − η × erreur × xᵢ`
  - Cette formule vient du fait que la dérivée combinée sigmoïde + BCE se simplifie en `(ŷ − y)`, ce qui évite de calculer la dérivée de la sigmoïde séparément
- **Persistance** : sauvegarde du couple `{W, B}` en JSON dans `models/baseline/model_baseline_<epochs>.json`

#### Hyperparamètres explorés

D'après `models/baseline/results_baseline.md` :


| Modèle sauvegardé         | Configuration documentée                                                                                                            | Précision |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | --------- |
| `model_baseline_100.json` | 100 époques                                                                                                                         | 73 %      |
| `model_baseline_120.json` | 100 époques *(le fichier markdown source affiche bien « 100 epochs » pour la ligne 120 — soit une typo, soit une saturation à 100)* | 73 %      |


> Le fichier source ne précise **pas explicitement le learning rate utilisé** pour ces runs ; il porte uniquement la note « les époques et les pas au-delà de 100 et 0.0001 ne sont pas pertinents », qui suggère que descendre sous lr=0.0001 ou dépasser 100 époques n'apporte plus rien. Le `trainer.py` du dépôt est lui paramétré sur `epochs=30, learning_rate=0.005` par défaut, ce qui correspond au fichier `model_baseline_30.json` non documenté dans les résultats.

L'observation traduit un modèle saturé : la régression logistique a atteint ses limites de capacité — un séparateur linéaire en 4096 dimensions ne peut pas modéliser les structures complexes des opacités pulmonaires.

> 💡 **Lecture pédagogique du score** : 73 % paraît honorable, mais le dataset est probablement déséquilibré (les images PNEUMONIA sont environ 3× plus nombreuses que les NORMAL dans le dataset original). Un classifieur qui dirait « toujours pneumonie » obtiendrait déjà ~75 %. Donc à ce stade la baseline n'apprend probablement pas grand-chose au-delà du déséquilibre des classes — d'où l'importance des métriques recall / F1 / AUC discutées en §6.

#### État d'avancement de la baseline

**✅ Acquis**

- Modèle entièrement codé en POO (`BaselineModel` avec `train`, `predict`, `save_model`, `load_model`)
- Pipeline data fonctionnel sur `chest_Xray/{train,test}/{NORMAL,PNEUMONIA}` en 64×64 niveaux de gris
- Persistance JSON (`{W, B}`) opérationnelle
- 3 modèles entraînés committés (`model_baseline_{30,100,120}.json`) + résultats dans `results_baseline.md`
- Scripts `run.bat` / `run.sh` pour lancer entraînement + test back-to-back

**❌ Manques côté ML**

- Pas de validation set (uniquement `train/` + `test/`, le dossier `val/` du dataset n'est pas exploité)
- Pas de cross-validation
- Pas de PCA (4096 features brutes en entrée d'un modèle linéaire — fléau de la dimensionnalité)
- Une seule métrique loggée : accuracy. Pas de recall, F1, AUC, matrice de confusion
- Pas de mini-batch (SGD pur)
- Pas d'early stopping ni de learning-rate scheduling
- Hyperparamètres en dur dans `trainer.py` (pas de CLI / fichier de config)
- Le `learning_rate` utilisé pour produire les modèles 100/120 époques n'est pas tracé dans les résultats

**❌ Manques côté intégration**

- Aucune connexion au dashboard web (le backend FastAPI ne sait piloter que le CNN)
- Format de sauvegarde `{W, B}` incompatible avec le format CNN `{format_version, layers: [...]}` — pour intégrer la baseline au dashboard il faudrait soit migrer son format, soit ajouter un loader dédié

**🟡 Estimation** : ~85 % du minimum viable, ~30 % d'une comparaison rigoureuse multi-algos.

---

### 3.2 MLP — *Multi Layer Perceptron*

**Branche** : `mlp/training_pneumonia`
**Fichiers clés** : `conception/mlp_fs/mlp.py`, `train_mlp.py`, `mlp_tester.py`, `conception/utils/{math_utils,image_processor,model_manager}.py`

#### Pipeline de données

Identique à la baseline (Pillow → niveaux de gris → 64×64 → flatten → /255), via `ImageProcessor.conversion_img(...)`. La data-augmentation par miroir horizontal est cette fois **activée par défaut** à l'entraînement.

#### Architecture

Réseau à **deux couches** : une couche cachée de 16 neurones, plus une couche de sortie à un seul neurone (sortie binaire).

```
Input (4096) ──► Hidden (16 neurones, sigmoid) ──► Output (1 neurone, sigmoid) ──► P(pneumonie)
```

Paramètres entraînables :

- **W1** : matrice de poids `16 × 4096` — chaque ligne représente les pixels qu'un neurone caché « regarde ». Initialisée avec `uniform(-0.1, 0.1)` (initialisation aléatoire bornée pour casser la symétrie — si tous les poids partaient à zéro, tous les neurones cachés apprendraient exactement la même chose)
- **B1** : vecteur de 16 biais
- **W2** : vecteur de 16 poids — la couche de sortie agrège les sorties des 16 neurones cachés
- **B2** : biais scalaire de sortie

#### Forward pass

```
A1[j]  = σ( Σₖ W1[j][k] × x[k] + B1[j] )    pour j = 0..15
ŷ      = σ( Σⱼ W2[j] × A1[j]   + B2     )
```

Chaque neurone caché produit son activation `A1[j]` à partir d'une combinaison linéaire des pixels passée dans la sigmoïde. La couche de sortie combine ces 16 activations en une probabilité finale.

#### Backpropagation (codée à la main, sans autograd)

C'est le cœur pédagogique du MLP : la rétropropagation utilise la **chain rule** pour distribuer l'erreur finale aux paramètres en remontant le réseau.

- **Erreur de sortie** : `dz2 = ŷ − y` (la dérivée combinée sigmoid + BCE simplifiée)
- **Mise à jour W2 / B2** :
  - `W2[j] ← W2[j] − η × dz2 × A1[j]`
  - `B2   ← B2   − η × dz2`
- **Erreur cachée** (chain rule via la dérivée de la sigmoïde `σ'(x) = σ(x) · (1 − σ(x))`) :
`dz1[j] = W2[j] × dz2 × A1[j] × (1 − A1[j])`
- **Mise à jour W1 / B1** :
  - `W1[j][k] ← W1[j][k] − η × dz1[j] × x[k]`
  - `B1[j]    ← B1[j]    − η × dz1[j]`

#### Choix algorithmiques

- **Activation sigmoïde sur les deux couches** — choix conservateur, permet de réutiliser les mêmes formules mathématiques que la baseline. L'inconvénient est connu : la sigmoïde sature pour des entrées larges (sa dérivée tend vers 0), ce qui ralentit la rétropropagation. **ReLU** sur la couche cachée serait une amélioration directe (voir §6)
- **Loss BCE** identique à la baseline
- **SGD pure** (une update par image, comme la baseline)

#### Hyperparamètres explorés


| Configuration                                           | Précision |
| ------------------------------------------------------- | --------- |
| 50 époques / 16 neurones / lr=0.005                     | **82 %**  |
| 55 époques / 16 neurones / lr=0.005 / data-augmentation | 77 %      |


Les ~9 points gagnés sur la baseline montrent que **la non-linéarité paye** : le MLP apprend des combinaisons de pixels que la régression logistique ne pouvait pas modéliser. En revanche la data-augmentation par miroir a *fait baisser* la précision (82 → 77). Plusieurs hypothèses :

- Avec seulement 16 neurones cachés, le réseau n'a pas assez de capacité pour apprendre à la fois les images originales et les miroirs ; il dilue son apprentissage
- Le miroir horizontal d'une radiographie n'est pas réaliste anatomiquement (cœur à gauche, etc.), donc le bruit ajouté est plus fort que le signal apporté
- Lr trop élevé pour absorber le doublement du dataset sans diverger

#### État d'avancement du MLP

**✅ Acquis (POO complète)**

- `mlp.py` — classe `MLP` avec init aléatoire (`uniform(-0.1, 0.1)`), shuffle d'époque, backprop manuelle complète
- `train_mlp.py` — script de training sur `chest_Xray/train`, sauvegarde du modèle
- `mlp_tester.py` — classe `MLPTester` qui charge un modèle et calcule l'accuracy
- `test_mlp.py` — script qui exécute le tester sur `chest_Xray/test`
- `image_processor.py` — pipeline data partagé (Pillow → 'L' → 64×64 → flatten → /255, augmentation miroir optionnelle)
- `math_utils.py` — sigmoid, prédiction, BCE, update SGD
- `model_manager.py` — save/load JSON dual baseline+MLP
- 3 modèles entraînés committés (`model_mlp_{1,50,55}_16.json`) + résultats dans `results_mlp.md`

**❌ Manques côté ML**

- **Une seule architecture explorée** : toujours 16 neurones cachés, jamais testé 32 / 64 / 128 ni multi-couches cachées (alors que le code permettrait d'élargir)
- **Sigmoïde sur la couche cachée** : remplacer par ReLU est l'amélioration la plus directe et la plus haut-de-gamme (évite la saturation des gradients)
- **Pas de validation set** ni de cross-validation
- **Pas de PCA** en amont (4096 features, même problème que la baseline)
- **Pas de mini-batch** (SGD pur, comme la baseline)
- **Pas d'early stopping ni de lr scheduling**
- **Une seule métrique : accuracy** (pas de recall / F1 / AUC / matrice de confusion)
- **Pas de sortie 3 classes** (NORMAL / VIRUS / BACTERIE — bonus du sujet)
- **Hyperparamètres en dur** dans `train_mlp.py`

**❌ Manques côté intégration**

- **Aucune connexion au dashboard web** — le MLP vit dans sa propre branche, le backend FastAPI / le frontend React n'en savent rien
- **Format de sauvegarde incompatible** avec celui du CNN (`{W1, B1, W2, B2}` vs `{format_version, layers: [...]}`)
- **Dernière activité git** sur le commit `4dd0170 update mlp poo` — branche stable mais figée

**🟡 Estimation**


| Critère                                                                        | État  |
| ------------------------------------------------------------------------------ | ----- |
| Minimum viable pour la soutenance (entraîne, sauve, recharge, score)           | ~85 % |
| Comparaison rigoureuse avec les autres algos (mêmes métriques, même protocole) | ~30 % |
| Intégration au dashboard                                                       | 0 %   |


---

### 3.3 CNN — *Convolutional Neural Network*

**Branches** : `cnn/architecture_setup` → `cnn/numba` → `cnn/training_pneumonia` → `cnn/training_dashboard` *(HEAD)*
**Fichiers clés** : `cnn/core/*.py` (Python pur), `cnn/numba/*.py` (CUDA), `train_mnist.py`, `model_io.py`, `apps/api/`, `apps/web/`

#### Pourquoi un CNN ?

Le défaut majeur du MLP, c'est qu'il **apprend par cœur la position des pixels** : si la pneumonie se déplace de quelques pixels d'une image à l'autre, le MLP est désorienté car les poids de ses neurones cachés sont indexés sur des positions fixes.

Le CNN résout ça avec deux idées :

1. **Filtres glissants** — au lieu d'un poids par pixel, on apprend de petits motifs (ex. 3×3) qui se promènent sur toute l'image. Le même filtre détecte un bord ou une texture **où qu'elle soit**, ce qui apporte l'**invariance par translation**
2. **Pooling** — un sous-échantillonnage qui rend le réseau robuste aux petits décalages, et réduit le coût de calcul des couches suivantes

#### Architecture des couches (toutes implémentées from-scratch)


| Couche                | Forward                                                                                                                                                         | Backward                                                                                                                                                                                                                               | Paramètres entraînables |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| `ConvolutionalLayer`  | Convolution `valid` (sans padding) avec `nb_filters` filtres de taille `filter_size × filter_size × input_depth`. Sortie = `(nb_filters, H − f + 1, W − f + 1)` | Trois calculs : (a) gradient des biais = somme du gradient de sortie, (b) gradient des filtres = corrélation entre input et output_grad, (c) gradient d'entrée = convolution pleine entre filtres et output_grad (atomic add côté GPU) | filtres, biais          |
| `ReLULayer`           | `max(0, x)` — passe la valeur si positive, met à zéro sinon                                                                                                     | Passe le gradient si l'input était positif, sinon zéro (la dérivée de ReLU est une indicatrice)                                                                                                                                        | aucun                   |
| `PoolingLayer`        | `max` ou `avg` pooling, stride configurable, padding optionnel                                                                                                  | **Max** : route le gradient au pixel argmax (mémorisé dans `max_value_map` pendant le forward). **Avg** : redistribue uniformément le gradient sur la fenêtre                                                                          | aucun                   |
| `FlattenLayer`        | Aplatit `(depth, h, w)` en vecteur 1D                                                                                                                           | Réorganise le vecteur en tenseur 3D                                                                                                                                                                                                    | aucun                   |
| `FullyConnectedLayer` | `y = Wx + b` (équivalent au cœur du MLP)                                                                                                                        | `dW = x ⊗ dy`, `dx = Wᵀ dy`                                                                                                                                                                                                            | poids, biais            |


**Initialisation des poids** : *He / Xavier-like uniforme* — `limit = sqrt(6 / fan_in)` pour les couches conv et FC. Le but est de garder la variance des activations stable d'une couche à l'autre, ce qui évite que les signaux saturent ou s'éteignent à mesure qu'ils traversent le réseau.

#### Architecture utilisée pour MNIST (`train_mnist.py`)

```
Input (1, 28, 28)
 ├─ Conv 16 filtres 5×5 ──► (16, 24, 24)
 ├─ ReLU
 ├─ MaxPool 2×2 stride 2 ──► (16, 12, 12)
 ├─ Conv 32 filtres 3×3 ──► (32, 10, 10)
 ├─ ReLU
 ├─ MaxPool 2×2 stride 2 ──► (32, 5, 5)
 ├─ Flatten ──► 800
 ├─ FullyConnected 800 → 128
 ├─ ReLU
 └─ FullyConnected 128 → 10 ──► Softmax (multi-classes 0..9)
```

`ProblemType.MULTI_CLASS` ⇒ activation **softmax** + perte **cross-entropy**. La fonction utilitaire `compute_fc_input_size(...)` calcule automatiquement la taille du vecteur en sortie de Flatten en suivant les formules `H − f + 1` (conv valide) et `H // s` (pooling), ce qui évite à la main les erreurs d'arithmétique de dimension à chaque modification d'archi.

#### Boucle d'entraînement (`NeuralNetwork.train` dans `cnn/nn.py`)

C'est le moteur générique partagé par les deux backends. Quelques points notables :

- **SGD avec mini-batch** : chaque couche expose `accumulate_grad()` pour accumuler le gradient sur N images, puis `update_accumulated()` qui applique la **moyenne**. Avec `batch_size=1` on retombe sur du SGD pur
- **Shuffle par époque** + `**epoch_limit`** pour utiliser à chaque epoch une nouvelle slice aléatoire du dataset complet (utile quand on entraîne sur un sous-ensemble pour gagner du temps)
- **Callbacks** :
  - `on_step(epoch, step, total_steps, loss) → bool` — si retourne `True`, l'entraînement s'arrête (utilisé pour le bouton « Pause / Stop » du dashboard)
  - `on_epoch_end(epoch, mean_loss, lr) → float | None` — retourne le nouveau learning rate, ou `None` pour stopper. Permet de brancher early stopping et ReduceLROnPlateau côté serveur
- **Reprise** : paramètres `start_epoch` / `start_step` pour continuer un training paused ou stoppé sans tout recommencer

#### Helpers (`cnn/core/helpers.py`)

Une seule classe `Helpers` couvre les quatre problèmes possibles, paramétrée par `ProblemType` :

- `REGRESSION` → MSE
- `BINARY` → sigmoid + BCE (dérivée combinée `ŷ − y`)
- `MULTI_CLASS` → softmax + cross-entropy (dérivée combinée `ŷ − y`)
- `MULTI_LABEL` → sigmoid + BCE par sortie

Astuces numériques :

- **Softmax stabilisé** : `exp(x − max(x))` pour éviter les overflows (sinon `exp(700)` plante)
- **Sigmoïde branchée** : deux formules selon le signe de `x`, là encore pour ne pas faire `exp` de très grandes valeurs

#### Backend Numba / CUDA (`cnn/numba/`)

Réimplémentation **GPU** des cinq couches via les kernels `@cuda.jit`. C'est ici que vit le gain de vitesse. Les kernels notables (`cnn/numba/kernels.py`) :

- `conv_forward_kernel` — grille 3D `(filter, row, col)`, chaque thread calcule un pixel de la feature map
- `conv_filter_gradient_kernel` — flatten en 1D pour mapper chaque `(filter, channel, h, w)` à un thread
- `conv_input_gradient_kernel` — `cuda.atomic.add` parce que plusieurs threads peuvent écrire au même endroit du gradient d'entrée (cellules partagées entre fenêtres voisines)
- `max_pool_forward_kernel` + `max_pool_backward_kernel` — route le gradient via `max_value_map`
- `fc_forward_kernel`, `fc_weight_gradient_kernel`, `fc_input_gradient_kernel`
- `relu_forward_kernel` / `relu_backward_kernel` — élémentwise, le plus simple à paralléliser
- `flatten_forward_kernel` / `flatten_backward_kernel` — calcul d'index 3D ↔ 1D dans le kernel, pas de copie mémoire

> ⚠️ **Compatibilité CUDA** : Numba 0.64 (utilisé ici) ne supporte **pas CUDA 13+**. Il faut donc soit un environnement CUDA 12.x, soit retomber sur le backend `python` CPU qui tourne en NumPy pur sans setup particulier. L'interface `NeuralNetwork` est identique entre les deux backends, donc le choix est purement runtime.

#### Sérialisation (`model_io.py`)

Le système de sauvegarde est conçu pour être **portable** (lisible entre backends) et **lisible humainement** (pas de pickle).

- `save_model(network, path)` produit un fichier `path.json` versionné :
  ```json
  {
    "format_version": 2,
    "backend": "python" | "numba",
    "problem_type": "multi_class_classification",
    "layers": [
      { "type": "ConvolutionalLayer", "nb_filters": 16, "filter_size": 5, ... },
      { "type": "ReLULayer" },
      ...
    ]
  }
  ```
  Chaque couche fournit `get_config()` (sérialisation) et `from_config(cfg)` (déserialisation), ce qui rend l'ajout d'un nouveau type de couche trivial : pas de modification de `model_io.py`, juste implémenter ces deux méthodes
- `save_training_state(...)` ajoute un sidecar `<path>_session.json` avec les **métadonnées de session** : époques complétées, courbes de loss / accuracy, hyperparamètres en cours, position dans l'epoch courante, etc. C'est ce qui permet au dashboard de **reprendre exactement** un entraînement après une pause ou un crash navigateur

#### État d'avancement du CNN

**✅ Acquis**

- Cinq couches from-scratch (`Convolutional`, `ReLU`, `Pooling`, `Flatten`, `FullyConnected`) avec forward + backward + update
- **Mini-batch** opérationnel via `accumulate_grad()` / `update_accumulated()` — le seul des trois algos à faire mieux que du SGD pur
- **Backend Python pur** + **backend Numba/CUDA** interchangeables, même API
- Sérialisation JSON portable et versionnée (`format_version: 2`, `get_config` / `from_config`)
- Sidecar `_session.json` pour reprendre un entraînement après pause/crash
- Helpers unifiés pour 4 types de problèmes (`REGRESSION`, `BINARY`, `MULTI_CLASS`, `MULTI_LABEL`)
- Boucle de training avec callbacks `on_step` / `on_epoch_end`
- Calculateur automatique de la taille de la couche FC (`compute_fc_input_size`) → modifier l'archi sans arithmétique manuelle
- Pipeline MNIST de bout en bout (lecture IDX, training, évaluation)

**❌ Manques côté ML**

- **Le CNN n'est pas entraîné sur `chest_Xray`** — il tourne sur MNIST (chiffres 28×28, 10 classes). C'est **le chantier numéro 1** : il faut :
  1. Réutiliser un pipeline data type `image_processor.py` pour produire des tenseurs `(1, 64, 64)` au lieu de `(1, 28, 28)`
  2. Basculer en `ProblemType.BINARY` (ou `MULTI_CLASS` si on vise le bonus 3 classes)
  3. Adapter `conv_pool_specs` à la nouvelle taille d'entrée (typiquement plus de filtres / une couche conv supplémentaire pour 64×64)
- **Pas de validation set** ni de cross-validation
- **Aucune métrique au-delà de accuracy + per-class** (recall / F1 / AUC manquent)
- **Pas de tests numériques** sur les couches (gradient check par différences finies) — critique avant le portage pneumonie pour avoir confiance dans la backprop

**❌ Manques côté intégration**

- Le dashboard est encore **« MNIST Workbench »** dans le titre (`apps/web/src/app/app.tsx`) — il faut renommer / découpler une fois le pipeline pneumonie branché
- Le canvas de dessin (`/drawing`) est conçu pour un input 28×28 mono-canal — à généraliser ou doubler par une route « upload image » pour la pneumonie
- Le service `mnist_service.py` est nommé en dur — à factoriser en `dataset_service.py` paramétré

**🟡 Estimation**


| Critère                                                                         | État  |
| ------------------------------------------------------------------------------- | ----- |
| Infrastructure CNN from-scratch (couches, backprop, mini-batch, GPU, save/load) | ~95 % |
| Application au cas pneumonie (le sujet du projet)                               | 0 %   |
| Dashboard fonctionnel sur MNIST                                                 | ~95 % |
| Métriques d'évaluation médicale                                                 | ~10 % |


---

## 4. Le tableau de bord web (`apps/`)

L'objectif du dashboard est de remplacer les anciennes interfaces Gradio par une vraie SPA avec un backend séparé, et de rendre l'entraînement **observable en temps réel** (loss, accuracy, logs, contrôle pause/stop) plutôt qu'un script qui tourne en aveugle dans un terminal.

### 4.1 Backend — `apps/api/` (FastAPI)

#### Endpoints exposés


| Endpoint                | Rôle                                                             |
| ----------------------- | ---------------------------------------------------------------- |
| `GET /api/health`       | ping de disponibilité                                            |
| `GET /api/train/state`  | snapshot complet de l'état d'entraînement                        |
| `POST /api/train/start` | démarre ou reprend un entraînement                               |
| `POST /api/train/pause` | met en pause + sauvegarde la session                             |
| `POST /api/train/stop`  | arrête + sauvegarde                                              |
| `GET /api/train/events` | flux **SSE** (Server-Sent Events) — événements live              |
| `GET /api/checkpoints`  | liste des modèles sauvegardés (`checkpoints/*.json`)             |
| `POST /api/evaluate`    | accuracy globale + par classe sur un checkpoint                  |
| `POST /api/predict`     | prédiction depuis une image (canvas web → tensor)                |
| `POST /api/network`     | infos d'architecture + heatmaps des filtres conv (visualisation) |


#### Pourquoi SSE plutôt que WebSocket ou polling ?

- **Polling** (refresh toutes les N secondes) : simple à coder mais inefficace, on rate des événements et on charge inutilement le serveur
- **WebSocket** : bidirectionnel, mais surdimensionné ici — on n'a besoin que d'un flux serveur → client
- **SSE** : flux HTTP unidirectionnel, supporté nativement par `EventSource` côté navigateur, retentative automatique en cas de coupure, et on peut **reprendre** depuis un `last_event_id` en cas de refresh — idéal pour les logs et les courbes live

#### `services/training_manager.py`

Le cœur du backend, c'est le `TrainingManager`. Il fait tourner l'entraînement **dans un thread séparé** pour ne pas bloquer FastAPI, et expose un état thread-safe au reste de l'API.

- **Concurrence** : `RLock` pour les sections critiques, `Condition` pour signaler les nouveaux événements aux clients SSE en attente (au lieu de polling sur la queue)
- **File d'événements** : `deque(maxlen=4000)` avec replay par `last_event_id` — un client qui se connecte (ou se reconnecte après refresh) peut récupérer les 4000 derniers événements à partir de l'ID où il s'était arrêté
- **Mécanismes de contrôle** :
  - **Pause / Stop flags** (`threading.Event`) lus dans le callback `on_step` à chaque image — l'entraînement s'arrête proprement à la prochaine fin de step et sauvegarde l'état
  - **Early stopping** (`patience`) — coupe automatiquement si la loss ne s'améliore pas pendant N époques
  - **ReduceLROnPlateau** — divise le learning rate par un facteur quand la loss stagne, pour affiner la convergence
  - **lr_decay exponentiel** — réduction progressive du lr à chaque epoch, par-dessus ReduceLROnPlateau
  - **Checkpoints périodiques** — sauvegarde tous les N epochs, avec le numéro d'epoch dans le nom de fichier
  - **Probe accuracy** — évaluation rapide sur 200 images du test set toutes les N étapes (configurable), pour suivre l'accuracy en cours d'epoch sans payer le coût d'une évaluation complète

### 4.2 Frontend — `apps/web/` (React + TypeScript + Vite + Tailwind + shadcn/ui)

#### Architecture **feature-based**

```
apps/web/src/
├── features/
│   ├── train/         (composants, API client, hook SSE, courbes live)
│   ├── evaluate/      (composants, API client)
│   ├── predict/       (canvas de dessin, visualiseur de réseau)
│   └── checkpoints/   (sélecteur, liste)
├── pages/             (composition des features par route)
├── shared/
│   ├── ui/            (primitives shadcn-style : Button, Card, Input, etc.)
│   └── lib/           (HTTP client, types partagés)
└── app/               (entry, providers React Query)
```

L'idée derrière ce découpage : chaque dossier `features/X/` est une unité **autonome et déplaçable**. On évite le piège du `components/` plat où tout finit dans le même dossier sans organisation logique.

#### Pages exposées

- `**/training`** — formulaire d'hyperparamètres (backend python/numba, epochs, lr, lr_decay, train_limit, test_limit, seed, checkpoint_every, early_stop_patience, batch_size, shuffle), boutons Start / Pause / Stop, courbes live de loss et accuracy (deux vues : par époque et par step), liste des époques complétées, panneau de logs auto-scrollé qui s'arrête de scroller si l'utilisateur remonte
- `**/evaluation**` — accuracy globale + tableau par classe, sur n'importe quel checkpoint sauvegardé
- `**/drawing**` — canvas freehand responsive (pointer events, support touch + souris + stylet), prédiction en temps réel après chaque trait, top-K avec barres de probabilité
- `**/checkpoints**` — sélection / activation d'un modèle, propagé globalement à toutes les autres pages via `localStorage`

#### UX et état partagé

- **Persistance localStorage** — tous les réglages du formulaire d'entraînement (backend, lr, limites, seed…) et le chemin du modèle actif sont sauvegardés et restaurés au refresh. Évite de retaper les mêmes valeurs à chaque session
- **SSE pour les courbes live** — le hook `use-training-events.ts` gère la connexion `EventSource`, les reconnexions, et le `last_event_id` pour ne pas perdre d'événements
- **Visualiseur de réseau** (`network-visualizer.tsx`) — récupère les filtres conv via `POST /api/network` et les affiche en heatmaps, ce qui permet de voir visuellement les motifs que le CNN a appris (typiquement des détecteurs de bords sur la première couche, des motifs plus complexes ensuite)

---

## 5. Synthèse cross-cutting — Vue consolidée

Au-delà des manques propres à chaque algorithme (détaillés en §3), il existe **des chantiers transverses** qui ne sont rattachés à aucune branche en particulier mais qui conditionnent la cohérence de l'ensemble.

### 5.1 Tableau récapitulatif des trois algorithmes


| Critère                            | Régression Logistique | MLP                         | CNN                                 |
| ---------------------------------- | --------------------- | --------------------------- | ----------------------------------- |
| **Code**                           | ✅ POO complète        | ✅ POO complète              | ✅ POO complète + 2 backends         |
| **Entraîné sur `chest_Xray`**      | ✅                     | ✅                           | ❌ (sur MNIST)                       |
| **Validation set / CV**            | ❌                     | ❌                           | ❌                                   |
| **PCA en amont**                   | ❌                     | ❌                           | N/A (extracteur natif)              |
| **Mini-batch**                     | ❌ (SGD pur)           | ❌ (SGD pur)                 | ✅                                   |
| **Early stopping / lr scheduling** | ❌                     | ❌                           | ✅                                   |
| **Métriques au-delà accuracy**     | ❌                     | ❌                           | ❌ (seulement per-class)             |
| **Save / load**                    | ✅ format `{W, B}`     | ✅ format `{W1, B1, W2, B2}` | ✅ format `{format_version, layers}` |
| **Intégration dashboard**          | ❌                     | ❌                           | ✅                                   |
| **Sortie 3 classes (bonus)**       | ❌                     | ❌                           | ❌                                   |
| **Tests unitaires**                | ❌                     | ❌                           | ❌                                   |
| **Score actuel**                   | 73 % accuracy         | 82 % accuracy               | (pneumonie pas encore évalué)       |


### 5.2 Chantiers transverses (touchent les 3 algos en même temps)

#### 🔴 Bloquants pour la soutenance

1. **Brancher le CNN sur `chest_Xray`** — sans ça, le CNN ne peut pas être comparé aux deux autres sur le même dataset. C'est le chantier qui débloque tout le reste
2. **Métriques d'évaluation médicale unifiées** — il faut une fonction commune qui calcule **Accuracy + Precision + Recall + F1 + ROC-AUC + matrice de confusion** sur n'importe quel modèle, et l'appliquer aux trois algos. Sans ça, comparer un modèle qui rate tous les faux négatifs à un modèle équilibré n'a pas de sens
3. **Validation croisée (K-Fold)** — un seul split train/test, sur un petit dataset déséquilibré, donne un score quasi aléatoire. Une stratifiée K-Fold (k=5) est le minimum pour pouvoir affirmer « le MLP est meilleur que la baseline »
4. **Confirmer save/load** sur les 3 algos avant la démo — re-train à la dernière minute = catastrophe assurée

#### 🟡 Importants mais pas bloquants

1. **PCA** sur baseline + MLP — passer de 4096 features à ~100 composantes accélère drastiquement l'entraînement et atténue le surapprentissage
2. **ReLU** sur la couche cachée du MLP — gain attendu non négligeable, modification minime
3. **Pipeline data unifié** — actuellement la baseline et le MLP ont chacun leur `utils/` avec des classes redondantes (`DataLoader` vs `ImageProcessor`). Factoriser dans un module commun éviterait la dérive
4. **Format de sauvegarde unifié** — les trois formats actuels (`{W, B}`, `{W1, B1, W2, B2}`, `{format_version, layers}`) sont incompatibles. Migrer la baseline et le MLP vers le format `format_version` du CNN permettrait :
  - une intégration dashboard pour les trois algos
  - un évaluateur générique commun
  - une page « comparaison » dans le dashboard qui charge n'importe quel modèle et le passe sur le même test set

#### 🟢 Nice-to-have / bonus sujet

1. **Sortie 3 classes** (NORMAL / VIRUS / BACTERIE) — le sous-dossier `PNEUMONIA/` du dataset contient déjà ces variantes dans les noms de fichiers (`person_*_virus_*.jpeg`, `person_*_bacteria_*.jpeg`). Migrer vers une softmax 3 neurones donne un point bonus sur le sujet
2. **Tests unitaires sur les couches CNN** — gradient check par différences finies (`f(x+ε) − f(x−ε) / 2ε ≈ ∇f`). Indispensable avant de partir sur des entraînements longs
3. **Plan B KNN** — si la convergence du CNN sur pneumonie pose problème dans les délais, un KNN spatial est trivial à coder et satisfait l'exigence « 3 algos comparés »
4. **Consolider / archiver `main`** — le squelette initial (Docker, scikit-learn) est obsolète. Soit on l'aligne sur `cnn/training_dashboard`, soit on documente clairement qu'il est figé

### 5.3 Pistes d'évolution synthétiques


| Modification                                                      | Algos concernés | Pourquoi                                                                 | Priorité        |
| ----------------------------------------------------------------- | --------------- | ------------------------------------------------------------------------ | --------------- |
| Brancher CNN sur `chest_Xray` 64×64 binaire                       | CNN             | Bloque la comparaison avec les 2 autres algos                            | 🔴 **Critique** |
| Module `metrics.py` commun (Accuracy, Recall, F1, AUC, confusion) | Les 3           | Métriques pertinentes en diagnostic médical (asymétrie du coût d'erreur) | 🔴 **Critique** |
| K-Fold Cross-Validation stratifiée (k=5)                          | Les 3           | Score robuste sur petit dataset déséquilibré                             | 🔴 **Critique** |
| Confirmer save/load sur les 3 algos avant démo                    | Les 3           | Re-train à la dernière minute = échec assuré                             | 🔴 **Critique** |
| PCA en amont (~100 composantes)                                   | LR + MLP        | Atténue le fléau de la dimensionnalité, accélère le training             | 🟡 Important    |
| ReLU sur couche cachée du MLP                                     | MLP             | Évite saturation des gradients sigmoïde                                  | 🟡 Important    |
| Pipeline data unifié (`dataset/`)                                 | Les 3           | Évite la duplication entre `DataLoader` et `ImageProcessor`              | 🟡 Important    |
| Format de sauvegarde unifié (`format_version`)                    | Les 3           | Permet un évaluateur commun + intégration dashboard                      | 🟡 Important    |
| Softmax 3 classes (NORMAL/VIRUS/BACTERIE)                         | MLP + CNN       | Bonus sujet                                                              | 🟢 Bonus        |
| Tests unitaires + gradient check CNN                              | CNN             | Confiance dans la backprop avant trainings longs                         | 🟢 Bonus        |
| KNN comme plan B                                                  | (nouvel algo)   | Filet de sécurité si le CNN ne converge pas à temps                      | 🟢 Plan B       |
| Consolider / archiver `main`                                      | repo            | Lever l'ambiguïté entre le scaffolding initial et le projet réel         | 🟢 Hygiène      |


### 5.4 Ordre d'attaque recommandé

1. ✅ **Étape 1** : Brancher le CNN sur `chest_Xray` 64×64 binaire (réutilise `image_processor.py` du MLP)
2. ✅ **Étape 2** : Créer `src/metrics.py` partagé — Accuracy, Recall, F1, AUC, matrice de confusion. Le brancher dans les trois testers (`tester.py`, `mlp_tester.py`, `apps/api/services/mnist_service.py`)
3. ✅ **Étape 3** : Implémenter une K-Fold stratifiée commune et lancer les trois algos dessus
4. ✅ **Étape 4** : Vérifier save/load sur les trois — entraîner une fois, recharger, ré-évaluer, valider que le score est identique
5. ✅ **Étape 5** : ReLU + PCA sur le MLP, mesurer le gain
6. ✅ **Étape 6** : Bonus 3 classes si le temps le permet

---

## 6. Glossaire

- **Forward pass** — propagation de l'entrée vers la sortie, calcule la prédiction
- **Backpropagation** — propagation de l'erreur de la sortie vers l'entrée via la *chain rule*, calcule les gradients
- **Chain rule** — règle de dérivation des fonctions composées, fondement mathématique de la backprop
- **SGD** (*Stochastic Gradient Descent*) — descente de gradient avec une mise à jour des poids par image (pas par batch)
- **Mini-batch** — accumulation des gradients sur N images avant mise à jour, lisse les updates
- **Sigmoïde** — `σ(x) = 1 / (1 + e⁻ˣ)`, sortie ∈ [0, 1], adaptée à la classification binaire
- **Softmax** — généralisation multi-classes, sorties ∈ [0, 1] qui somment à 1, interprétables comme une distribution de probabilité
- **ReLU** (*Rectified Linear Unit*) — `max(0, x)`, fonction d'activation non-linéaire la plus utilisée, ne souffre pas de la saturation des gradients comme la sigmoïde
- **BCE** (*Binary Cross Entropy*) — `−[y·log(p) + (1−y)·log(1−p)]`, perte standard pour la classification binaire
- **Cross-Entropy** — généralisation multi-classes : `−Σ yᵢ·log(pᵢ)`
- **Convolution** — produit scalaire glissant entre un filtre et une fenêtre de l'image, produit une feature map
- **Feature map** — sortie d'une couche de convolution, indique où le motif du filtre a été détecté
- **Max Pooling** — sous-échantillonnage gardant le maximum d'une fenêtre, robustifie aux petites translations
- **Padding** — ajout de zéros autour de l'image pour conserver la taille après convolution
- **Stride** — pas de déplacement de la fenêtre (de convolution ou de pooling)
- **Initialisation Xavier / He** — initialisation des poids calibrée sur le `fan_in` pour stabiliser la propagation du signal à travers les couches
- **Early stopping** — arrêt prématuré de l'entraînement si la loss de validation ne s'améliore plus pendant N époques
- **ReduceLROnPlateau** — réduction du learning rate quand la loss stagne, pour affiner la convergence
- **SSE** (*Server-Sent Events*) — flux HTTP unidirectionnel serveur → client, parfait pour streamer des logs ou métriques live
- **Atomic add** (CUDA) — addition GPU thread-safe, nécessaire quand plusieurs threads écrivent au même endroit (cas du gradient d'entrée d'une convolution)

