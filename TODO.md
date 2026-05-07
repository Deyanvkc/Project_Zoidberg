# ❌ Ce qui reste à faire — T-DEV-810 Zoidberg 2.0

> Liste actionnable de ce qui manque, classé par criticité. Pour le détail des étapes (fichiers, code, estimations), voir [`ROADMAP.md`](./ROADMAP.md). Pour ce qui est déjà fait, voir [`DONE.md`](./DONE.md).

---

## 🔴 Bloquant — sans ça, le projet n'est pas soutenable

### CNN sur le dataset pneumonie
- [ ] Créer `train_pneumonia.py` (calqué sur `train_mnist.py`)
- [ ] Loader Pillow pour produire des tenseurs `(1, 64, 64)` (pas flatten)
- [ ] Adapter `conv_pool_specs` pour 64×64 (ajouter une couche conv/pool)
- [ ] Basculer en `ProblemType.BINARY` (output_size=2 ou 1)
- [ ] Ajouter un sélecteur dataset dans `apps/api/schemas.py` + `apps/web` formulaire training
- [ ] Renommer `mnist_service.py` → `dataset_service.py` paramétré
- [ ] Lancer un premier training de validation et vérifier la convergence

### Métriques d'évaluation médicale
- [ ] Créer `src/metrics.py` avec `confusion_matrix()`, `precision_recall_f1()`, `roc_auc()`, `classification_report()`
- [ ] Brancher dans `conception/baseline_fs/tester.py`
- [ ] Brancher dans `conception/mlp_fs/mlp_tester.py`
- [ ] Brancher dans `apps/api/services/mnist_service.py:evaluate_saved_model`
- [ ] Étendre `EvaluateResponse` (`apps/api/schemas.py`) avec les nouvelles métriques
- [ ] Afficher dans `apps/web/src/features/evaluate/` (tableau + matrice de confusion)

### Validation croisée (K-Fold stratifiée)
- [ ] Créer `src/cross_validation.py` avec `stratified_k_fold()` + `run_cv()`
- [ ] Créer `scripts/compare_algos.py` qui lance les 3 algos sur le même K-Fold
- [ ] Produire un tableau comparatif final (Accuracy ± std, Recall ± std, F1 ± std, AUC ± std)
- [ ] Premier run : `epoch_limit=500` pour aller vite ; full run : overnight

### Vérifier save/load avant la démo
- [ ] Créer `tests/test_persistence.py`
- [ ] Test : train → save → reload → re-evaluate → vérifier scores identiques
- [ ] Pour la baseline
- [ ] Pour le MLP
- [ ] Pour le CNN

---

## 🟡 Important — gros gain qualitatif

### Améliorations MLP
- [ ] Remplacer la sigmoid de la couche cachée par ReLU
- [ ] Ajuster le lr (probablement le diviser par 5 — ReLU laisse passer des gradients plus larges)
- [ ] Tester d'autres tailles de couche cachée (32, 64, 128 neurones)
- [ ] Tester un MLP à 2 couches cachées

### PCA en amont
- [ ] Créer `conception/utils/pca.py` from-scratch (utilise `np.linalg.eigh`)
- [ ] `fit()` sur le train, `transform()` sur train + test
- [ ] Sauvegarder les composantes principales avec le modèle (sinon inférence cassée)
- [ ] Tester avec K=50, 100, 200 composantes
- [ ] Brancher en amont de la baseline ET du MLP
- [ ] Comparer perf avant/après PCA

### Mini-batch sur baseline et MLP
- [ ] Adapter `BaselineModel.train()` pour accumuler les gradients sur N images
- [ ] Idem pour `MLP.train()`
- [ ] Comparer : convergence plus stable, peut-être plus rapide

### Pipeline data unifié
- [ ] Créer un module `dataset/` à la racine
- [ ] `dataset/pneumonia.py` — loader unique avec mode flat (LR/MLP) ou tenseur 3D (CNN)
- [ ] Supprimer les `conception/utils/data_loader.py` et `image_processor.py` redondants
- [ ] Vérifier que la méthode `img.get_flattened_data()` marche, sinon basculer sur `img.getdata()` standard

### Format de sauvegarde unifié
- [ ] Implémenter `get_config()` / `from_config()` dans `BaselineModel`
- [ ] Idem dans `MLP`
- [ ] Migrer baseline et MLP vers le format `format_version: 2` du CNN
- [ ] Bénéfice : évaluateur générique commun + intégration dashboard

---

## 🟢 Nice-to-have — bonus et polish

### Bonus 3 classes (NORMAL / VIRUS / BACTERIE)
- [ ] Détecter le type via regex sur les noms de fichiers (`*_virus_*.jpeg`, `*_bacteria_*.jpeg`)
- [ ] Adapter le loader pour produire 3 labels
- [ ] Basculer en `ProblemType.MULTI_CLASS` avec softmax 3 sorties
- [ ] Adapter pour MLP et CNN (la baseline reste binaire par construction)
- [ ] Étendre les métriques à `n_classes=3`
- [ ] Adapter l'affichage dashboard pour 3 classes

### Tests gradient sur les couches CNN
- [ ] Créer `tests/test_gradients.py`
- [ ] Implémenter `gradient_check()` par différences finies
- [ ] Test pour `ConvolutionalLayer`
- [ ] Test pour `PoolingLayer`
- [ ] Test pour `FullyConnectedLayer`
- [ ] Test pour `ReLULayer`
- [ ] Test pour `FlattenLayer`

### Intégration dashboard pour les 3 algos
- [ ] Le dashboard ne sait piloter que le CNN — étendre pour LR + MLP
- [ ] Sélecteur d'algorithme dans le formulaire training
- [ ] Affichage des résultats / courbes uniformes pour les 3
- [ ] Page « comparaison » qui charge 3 modèles et les évalue côte-à-côte

### Hygiène repo
- [ ] Décider du sort de la branche `main` (consolider depuis `cnn/training_dashboard` ou archiver)
- [ ] Merger les branches algos une fois unifiées
- [ ] Renommer le dashboard de « MNIST Workbench » à un titre générique
- [ ] Mettre à jour `README.md` une fois le portage pneumonie fini
- [ ] Compléter `ARCHITECTURE.md` avec les nouvelles décisions

### KNN comme plan B (optionnel)
- [ ] Si la convergence du CNN sur pneumonie pose problème dans les délais
- [ ] Implémentation triviale : distance euclidienne entre images flatten
- [ ] Satisfait l'exigence « 3 algos comparés » sans risque technique

---

## 🔴 Data handling — chantier transverse

### Acquisition & layout du dataset
- [ ] Créer `scripts/download_dataset.py` qui télécharge le dataset Kaggle Chest X-Ray Pneumonia (via `kaggle` CLI ou lien direct)
- [ ] Documenter la structure attendue : `data/chest_Xray/{train,test,val}/{NORMAL,PNEUMONIA}/`
- [ ] Vérifier les checksums / la taille attendue après téléchargement
- [ ] Ajouter une note dans `README.md` sur la procédure d'obtention (le dataset n'est pas committé, voir `.gitignore`)
- [ ] Documenter la licence du dataset et la citation Kaggle/Mendeley

### Exploration & analyse du dataset (EDA)
- [ ] Créer `notebooks/eda_pneumonia.ipynb` — analyse exploratoire :
  - Compter les images par split × classe (`train/NORMAL`, `train/PNEUMONIA`, `test/NORMAL`, etc.)
  - Quantifier le déséquilibre des classes (ratio NORMAL:PNEUMONIA, par split)
  - Distribution des dimensions d'images originales (avant resize)
  - Histogrammes d'intensité par classe (NORMAL vs PNEUMONIA)
  - Visualiser 5-10 échantillons par classe
  - Vérifier les fichiers corrompus / non-image dans les dossiers
- [ ] Documenter les findings dans `docs/DATASET.md`

### Pipeline data unifié et configurable
- [ ] Créer un module `dataset/` à la racine
- [ ] `dataset/pneumonia.py` — loader unique avec paramètres :
  - `output_format`: `"flat"` (pour LR/MLP) ou `"tensor3d"` (pour CNN)
  - `image_size`: 64 par défaut, paramétrable
  - `n_classes`: 2 (binaire) ou 3 (NORMAL/VIRUS/BACTERIE)
  - `augment`: liste d'augmentations à appliquer
  - `cache`: mettre les images préprocessées en RAM ou en pickle pour éviter de re-décoder à chaque epoch
- [ ] Supprimer les `conception/utils/data_loader.py` et `image_processor.py` redondants
- [ ] **Bug à vérifier** : `img.get_flattened_data()` n'existe pas en Pillow standard — la méthode correcte est `img.getdata()`. Tester si le code actuel marche réellement ou s'il y a une dépendance custom

### Splits & validation
- [ ] Utiliser le dossier `val/` du dataset Kaggle (actuellement ignoré par tous les algos)
- [ ] Documenter la stratégie de split (train/val/test) et la justifier
- [ ] Pour la K-Fold (voir bloc bloquant) : décider si on fold sur `train+val` et garde `test` figé, ou si on fold sur tout
- [ ] Stratification : préserver le ratio NORMAL:PNEUMONIA dans chaque fold

### Gestion du déséquilibre des classes
- [ ] Documenter le ratio actuel (~75 % PNEUMONIA dans train) et son impact
- [ ] Choisir et implémenter une stratégie au moins sur le CNN :
  - **Option A** : oversampling de la classe minoritaire NORMAL
  - **Option B** : class weights dans la loss (BCE pondérée)
  - **Option C** : undersampling de PNEUMONIA
- [ ] Comparer les performances avec / sans correction du déséquilibre

### Augmentation de données
- [ ] Actuellement seul le miroir horizontal est implémenté côté MLP — et il fait *baisser* la perf
- [ ] Tester d'autres augmentations cohérentes avec une radiographie :
  - Petites rotations (±5°)
  - Translations (±5 pixels)
  - Variation de luminosité / contraste
  - **Pas** de miroir horizontal sur radiographies (asymétrie cœur/poumons)
  - **Pas** de miroir vertical
- [ ] Documenter quelles augmentations sont raisonnables médicalement et lesquelles sont du bruit

### Normalisation
- [ ] Actuellement : division par 255 → valeurs ∈ [0, 1]
- [ ] Tester la normalisation par mean/std (calculé sur le train set, appliqué identiquement à test/val)
- [ ] Documenter le choix retenu

---

## 🟡 Documentation — chantier transverse

### Setup & onboarding
- [ ] Créer `INSTALL.md` ou `SETUP.md` détaillé :
  - Prérequis (Python 3.10+, Node 18+, uv, optionnellement CUDA 12.x)
  - Étape 1 : cloner le repo
  - Étape 2 : `uv sync` + `npm install` + `cd apps/web && npm install`
  - Étape 3 : télécharger le dataset chest_Xray
  - Étape 4 : (optionnel) télécharger MNIST pour valider le CNN
  - Étape 5 : `npm run dev`
  - Troubleshooting : erreurs CUDA, ports occupés, dépendances manquantes
- [ ] Mettre à jour `README.md` racine pour refléter le projet réel (actuellement orienté MNIST)
- [ ] Ajouter un badge / statut de la branche (« stable », « WIP », etc.)

### Documentation technique des algorithmes
- [ ] Créer `docs/ALGORITHMS.md` avec une vue pédagogique des 3 algos :
  - Régression Logistique : intuition, math, pseudocode, limites
  - MLP : intuition, math, backprop pas-à-pas, choix d'archi
  - CNN : intuition (invariance par translation), math des conv/pool, choix de filter sizes
  - Comparaison synthétique des 3 (forces/faiblesses, complexité algo, complexité computationnelle)
- [ ] Ajouter des **schémas** :
  - Diagramme de l'architecture de chaque réseau (svg ou ASCII art enrichi)
  - Schéma de flux de données : image → preprocessing → modèle → loss → backprop
  - Schéma de l'architecture web (frontend ↔ backend ↔ training thread ↔ disque)

### Documentation de l'API
- [ ] Vérifier que FastAPI génère bien un Swagger sur `/docs` et `/redoc`
- [ ] Annoter chaque endpoint avec une docstring claire (description + exemple de payload)
- [ ] Créer `docs/API.md` ou laisser Swagger faire — au choix
- [ ] Documenter le format des événements SSE (types : `state`, `log`, `step`, `epoch_start`, `epoch_end`, `paused`, `stopped`, `completed`, `error`, `ping`)

### Documentation des choix de design (ADR)
- [ ] Créer `docs/decisions/` avec un fichier par décision majeure :
  - ADR-001 : pourquoi from-scratch (pas de PyTorch/TensorFlow)
  - ADR-002 : pourquoi 3 algos (LR, MLP, CNN)
  - ADR-003 : pourquoi POO partout
  - ADR-004 : pourquoi MNIST en validation intermédiaire pour le CNN
  - ADR-005 : pourquoi FastAPI + SSE plutôt que WebSocket ou polling
  - ADR-006 : pourquoi React feature-based plutôt que composants plats
  - ADR-007 : pourquoi format JSON `format_version` plutôt que pickle
  - ADR-008 : pourquoi Numba/CUDA plutôt que CuPy ou JAX

### Model cards
- [ ] Créer `docs/MODEL_CARDS.md` — un bloc par modèle entraîné committé :
  - Nom du fichier
  - Algo + architecture
  - Hyperparamètres exacts (lr, epochs, batch_size, seed)
  - Dataset + split utilisé
  - Métriques obtenues (accuracy, recall, F1, AUC, matrice de confusion)
  - Date d'entraînement
  - Bugs / limitations connues

### Documentation pour la soutenance
- [ ] Créer `docs/DEMO.md` — script de démo :
  - Plan de présentation (5-10 minutes)
  - Commandes à taper en live
  - Slides ou points-clés à montrer
  - Questions probables du jury + réponses préparées
- [ ] Préparer un screencast court (30-60s) qui montre le dashboard en action
- [ ] Préparer 2-3 « plot money shots » : courbes de loss/accuracy, matrice de confusion, ROC

### Tour guidé du code
- [ ] Créer `docs/CODE_TOUR.md` — pour qu'un nouveau venu navigue en 15 min :
  - « Si tu veux comprendre la baseline → commence par `baseline_model.py:predict()` puis `train()` »
  - « Si tu veux comprendre la backprop CNN → lis `convolutional_layer.py:backward()` »
  - « Si tu veux ajouter un endpoint API → modèle dans `schemas.py`, route dans `main.py`, service dans `services/` »
  - Pointeurs file:line vers les fonctions clés

---

## 🟡 Reproductibilité & experiment tracking

### Seed & déterminisme
- [ ] Documenter quels random seeds sont utilisés et où
- [ ] Ajouter un paramètre `--seed` à tous les scripts d'entraînement
- [ ] Vérifier qu'un même seed produit des poids identiques (test de reproductibilité)
- [ ] Pour le CNN GPU : noter que CUDA introduit du non-déterminisme par défaut (ordre des atomic adds)

### Verrouillage des dépendances
- [ ] Vérifier que `requirements.txt` (ou `pyproject.toml`) est à jour et complet
- [ ] Vérifier que `package-lock.json` est committé pour le frontend
- [ ] Documenter les versions exactes (Python 3.10.x, Numba 0.64.x, CUDA 12.x si utilisé)

### Tracking des expériences
- [ ] Choisir une stratégie minimale (sans MLflow / Weights & Biases) :
  - **Option A** : un CSV `experiments/runs.csv` avec une ligne par run (date, algo, hyperparams, métriques)
  - **Option B** : un dossier `experiments/<timestamp>/` avec `config.json` + `metrics.json` + `model.json` + `logs.txt` par run
- [ ] Compléter automatiquement à chaque entraînement
- [ ] Petit script `scripts/list_experiments.py` qui affiche un tableau

### Profiling & benchmarks
- [ ] Mesurer le temps d'entraînement par epoch sur les 3 algos (CPU vs GPU pour le CNN)
- [ ] Mesurer le temps d'inférence par image
- [ ] Documenter dans `docs/BENCHMARKS.md`

---

## Estimation totale

| Bloc | Effort |
|---|---|
| 🔴 Bloquant (CNN pneumonie + metrics + CV + save/load + data handling de base) | ~6-7 jours |
| 🟡 Important (améliorations ML + documentation principale + reproductibilité) | ~5-6 jours |
| 🟢 Nice-to-have (3 classes + tests + dashboard 3 algos + ADR + model cards + tour guidé) | ~4-5 jours |
| **Total full polish** | **~15-18 jours** |

À répartir entre les membres de l'équipe. Le CNN sur `chest_Xray` (priorité 1) débloque tout le reste — c'est par là qu'il faut commencer. La doc et le data handling peuvent être faits **en parallèle** par d'autres membres de l'équipe pendant que le CNN tourne.
