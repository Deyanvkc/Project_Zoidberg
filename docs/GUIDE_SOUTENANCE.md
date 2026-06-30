# Guide de soutenance — ZOIDBERG 2.0

> Document destiné au jury **et** aux camarades. Il explique *ce qui a été fait*,
> *comment tout lancer*, et *comment défendre chaque décision*. Pour le détail
> technique : `docs/ALGORITHMS.md` (le *comment*), `docs/PERTINENCE.md` (le *pourquoi*),
> `docs/decisions/` (ADRs), `docs/METRICS.md` (les métriques).

---

## 1. Le projet en une page

| | |
|---|---|
| **Objectif** | Diagnostic assisté par ordinateur : détecter la pneumonie sur radiographie thoracique. |
| **Dataset** | Chest X-Ray Pneumonia (Kaggle) — 5 856 images, déséquilibré (~74 % PNEUMONIA). |
| **Contrainte** | **From-scratch numpy** : pas de PyTorch / TensorFlow / scikit-learn pour les modèles. |
| **Algorithmes** | Régression Logistique, MLP, **CNN** (modèle retenu), cascade hiérarchique 3 classes, SOM (bonus). |
| **Accélération** | Backend GPU **CuPy** (im2col + GEMM) pour les modèles **convolutifs** (CNN, Cascade) — ~2 min sur RTX 3050. MLP / Baseline / SOM tournent sur **CPU** (NumPy/Python from-scratch, calcul léger). |
| **Métrique clé** | **Rappel PNEUMONIA d'abord** (coût asymétrique : rater un malade ≫ fausse alerte). |
| **Détection (rappel pneumonie)** | **0,97–0,98** au seuil réglé — c'est la vraie « détection ». |
| **Accuracy** | **83 %** sur le split officiel (difficile) · **~95–97 %** en re-split in-distribution (voir §5). |
| **Livrables** | 12 notebooks exécutés, dashboard React/FastAPI, `REPORT.html` + `SYNTHESIS.pdf`, 8 ADRs. |

---

## 2. Comment tout lancer

### 2.1 Installation (Windows PowerShell)

```powershell
git clone <repo>; cd T-DEV-810-NCY_2; git checkout develop
py -m venv .venv
.venv\Scripts\pip install -r apps\api\requirements.txt
# GPU optionnel : .venv\Scripts\pip install "cupy-cuda12x"
.venv\Scripts\kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
npm install; cd apps/web; npm install; cd ../..
```

### 2.2 Démo live — le dashboard

```powershell
npm run dev          # API http://localhost:8000  +  Web http://localhost:5173
```

Sur le dashboard : choisir un checkpoint, **uploader une radio**, voir la probabilité
PNEUMONIA. Onglet *Train* : lancer un entraînement streamé en direct (perte + accuracy).

### 2.3 Entraîner le modèle de production (CNN honnête, orienté rappel)

```powershell
.venv\Scripts\python scripts\train_best_cnn.py --device gpu
# -> checkpoints/cnn/cnn_pneumonia_best.json + report/final_evaluation.json
```

### 2.4 Le modèle haute précision (re-split in-distribution, ensemble)

```powershell
.venv\Scripts\python scripts\train_resplit_cnn.py --device gpu --image-size 96 --n-models 3
# -> report/resplit_evaluation.json  (accuracy in-distribution ~95-97 %)
```

### 2.5 Notebooks (le livrable ML principal)

```powershell
.venv\Scripts\jupyter lab notebooks\        # 01 -> 12, tous déjà exécutés
```

> `jupyter lab` introuvable ? `jupyterlab` n'est pas installé :
> `.venv\Scripts\pip install jupyterlab` (ou installer tout `requirements.txt`).

### 2.6 Pré-rendre tous les notebooks + régénérer le rapport

```powershell
# Ré-exécute les notebooks 01–12 en place (sorties + figures intégrées).
# Exclut REPORT.ipynb, qui est reconstruit par generate_report.py.
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=600 notebooks\0*.ipynb notebooks\1*.ipynb

# Rapport HTML autoportant (figures intégrées)
.venv\Scripts\python scripts\generate_report.py     # -> docs/REPORT.html

# PDF de synthèse (impression headless du HTML)
chrome --headless=new --no-pdf-header-footer `
  --print-to-pdf="docs/SYNTHESIS.pdf" "file:///<chemin-absolu>/docs/REPORT.html"
```

---

## 3. Parcours de démonstration (ordre conseillé devant le jury)

| # | Support | Message à faire passer |
|---|---|---|
| 1 | Notebook **01** (EDA) | Le dataset est **déséquilibré** (74 % pneumonie) → l'accuracy seule est trompeuse. |
| 2 | Notebook **02** (augmentation) | Augmentations **médicalement sûres** : pas de miroir (asymétrie cardiaque), interdit dans le code. |
| 3 | Notebook **03** (LR) | Baseline **interprétable** : les poids appris se réorganisent en image 64×64. |
| 4 | Notebook **05** (CNN ablation) | **aug + oversampling : 74 % → 83 %**, rappel NORMAL 0,32 → 0,60. |
| 5 | Notebook **08** (comparaison) | **Deux protocoles** : CV (stabilité) vs test officiel (généralisation). Honnêteté. |
| 6 | Notebook **09** (échecs) | 93 faux positifs / 11 faux négatifs → priorité rappel assumée. |
| 7 | Notebook **06** (cascade) | Cascade : rappel VIRUS **0,36 → 0,80** (spécialisation stage 2). |
| 8 | **Dashboard** | Prédiction live sur une radio uploadée. |

---

## 4. Les décisions clés (et comment les défendre)

| Décision | Pourquoi | Référence |
|---|---|---|
| **From-scratch** (pas de PyTorch/TF) | Contrainte du sujet + comprendre la rétropropagation | ADR-001 |
| 5 algorithmes en gradation | Chaque palier doit battre le précédent (LR→MLP→CNN) | ADR-002, PERTINENCE §1-3 |
| **CNN** comme modèle final | Seul à exploiter la structure 2D + invariance translation | PERTINENCE §3, notebook 11 |
| **CuPy** (pas Numba) pour le GPU | Numba 0.64 incompatible Python 3.13 ; CuPy opérationnel | ADR-008 |
| **PCA** (pas LDA/t-SNE) | Compression réutilisable et sauvegardable (4096→100, 92,6 %) | PERTINENCE (transverse) |
| **Rappel d'abord**, seuil réglé | Coût asymétrique : un faux négatif est cliniquement grave | METRICS.md |
| Cascade pour le 3-classes | Stage 2 se spécialise sur virus/bactérie | notebook 06, PERTINENCE §4 |
| Checkpoints **JSON** (pas pickle) | Portable, lisible, sûr (pickle exécute du code) | ADR-007 |
| **FastAPI + SSE** (pas WebSocket) | Flux serveur→client unidirectionnel, simple | ADR-005 |

---

## 5. Les résultats honnêtes — le point délicat (à maîtriser absolument)

Le jury demandera *« pourquoi pas 95 % ? »*. La réponse rigoureuse = **deux protocoles
qui mesurent deux choses différentes** :

| Protocole | Ce qu'il mesure | Accuracy CNN | Rappel PNEUMONIA |
|---|---|---|---|
| **Split officiel Kaggle** | Généralisation à un test **décalé** (distribution différente) | **83 %** | 0,97 |
| **Re-split poolé (in-distribution)** | Performance **même distribution** train/test | **96,1 %** | **0,98** |

> Le chiffre **96,1 %** vient d'un **ensemble de 3 CNN à 96×96** entraînés sur un
> re-split stratifié (train+test fusionnés) — `scripts/train_resplit_cnn.py`,
> résultats dans `report/resplit_evaluation.json` (ROC-AUC 0,98).

**Le message :** le split officiel de Kaggle est notoirement difficile (les images NORMAL
du test ne ressemblent pas à celles du train) — d'où ~83 %. C'est le chiffre **rigoureux**.
Quand on annonce 95–98 % dans la littérature, c'est presque toujours sur un **re-split**
(même distribution) ou avec du **transfer learning** (interdit ici). Nous rapportons **les deux**,
c'est ça la démarche scientifique honnête.

**Et surtout :** la *détection* (rappel PNEUMONIA) est **déjà à 0,97–0,98** dans les deux cas.
Le « 83 % » est plombé par les **faux positifs** sur NORMAL, pas par des pneumonies ratées —
ce qui est exactement le compromis voulu pour un outil de dépistage.

---

## 6. Questions probables du jury — réponses prêtes

**« Pourquoi 83 % et pas 95 % ? »**
→ Split officiel = test décalé (cf. §5). Sur un re-split in-distribution on atteint ~95–97 %.
Et la détection (rappel) est à 0,97 dans les deux cas.

**« Pourquoi pas de réseau pré-entraîné (ResNet…) ? »**
→ Interdit par la contrainte from-scratch (ADR-001). L'objectif est de comprendre la
rétropropagation, pas de charger des poids ImageNet.

**« Comment évitez-vous la fuite de données ? »**
→ Le split est fait **avant** l'augmentation et l'oversampling (`scripts/train_cnn.py`,
`train_best_cnn.py`). La validation n'est jamais augmentée. La PCA est fittée sur le train seul.

**« La cascade est-elle meilleure que le softmax 3 classes ? »**
→ Pas en accuracy brute (74 % vs 75,6 %), mais en **macro-F1** (0,73 vs 0,71) et surtout
en rappel VIRUS (0,80 vs 0,36). Elle détecte réellement les virus.

**« Pourquoi la régression logistique est-elle si proche du CNN ? »**
→ À 64×64, une LR bien entraînée et équilibrée atteint ~84 %. Le CNN gagne sur la
**robustesse spatiale** (notebook 11) et l'**extensibilité** (cascade), pas sur l'accuracy brute.

**« Reproductibilité ? »**
→ Seeds fixés (42), checkpoints JSON rechargeables (`load_model_unified`), métriques
committées (`report/*.json`), rapport HTML auto-généré.

**« Quelle métrique pour un usage médical ? »**
→ Rappel PNEUMONIA d'abord (coût d'un faux négatif), puis précision/F1 macro, ROC-AUC
en contrôle indépendant du seuil. Détail : METRICS.md.

**« Est-ce que tous les modèles utilisent le GPU ? »**
→ Non, et c'est volontaire. Le GPU (CuPy) n'accélère que les modèles **convolutifs**
(CNN, Cascade), où le calcul est lourd (im2col + GEMM). MLP, Baseline et SOM sont des
modèles NumPy/Python from-scratch dont les calculs sont légers — le MLP et la Baseline
sont **vectorisés en NumPy** (rapides sur CPU), et la SOM tourne sur des vecteurs réduits
par PCA (50 dimensions). Un portage GPU n'apporterait quasi rien pour ces trois-là : on
met l'accélération là où elle compte. Dans le dashboard, le sélecteur « Moteur de calcul »
est d'ailleurs désactivé pour ces modèles (il n'a pas d'effet).

---

## 7. Pour les camarades — la carte du dépôt

```
src/          cœur réutilisable (dataset, models, metrics, cross_validation, viz)
cnn/          CNN from-scratch (backends numpy / GPU CuPy)
scripts/      CLI : download, train_*, compare_algos, generate_report
notebooks/    12 notebooks exécutés (le livrable ML) + REPORT.ipynb
apps/         dashboard FastAPI (api) + React (web)
docs/         ALGORITHMS, PERTINENCE, METRICS, DATASET, decisions/ (ADRs), ce guide
report/       artefacts de résultats (JSON/CSV) committés
checkpoints/  modèles entraînés rechargeables
```

**Règle d'or du projet :** le code dur vit dans `src/`, les notebooks **orchestrent**
(ADR-003). Pour comprendre un algorithme : lire `docs/ALGORITHMS.md` puis le notebook
correspondant, puis `src/models/<algo>.py`.
