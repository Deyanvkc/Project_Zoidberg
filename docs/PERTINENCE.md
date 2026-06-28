# Pertinence des algorithmes — journal de décision

> `ALGORITHMS.md` explique **comment** fonctionne chaque algorithme.
> Ce document explique **pourquoi** chacun a été choisi, comparé, puis retenu
> ou écarté. Il se lit comme un journal de décision d'ingénierie, pas comme un
> cours. Pour le code, voir `src/models/` et `cnn/` ; pour les chiffres, le
> notebook 08 et `docs/REPORT.html`.

---

## Cadre de décision

Le problème n'est pas « classer des images » mais **dépister une pathologie**.
Trois contraintes orientent tous les choix qui suivent :

1. **Coût d'erreur asymétrique.** Un faux négatif (pneumonie manquée) est
   cliniquement bien plus grave qu'un faux positif (relecture inutile). La
   métrique de sélection est donc le **rappel `PNEUMONIA`** d'abord, la
   précision ensuite (`docs/METRICS.md`).
2. **Déséquilibre des classes.** Le split d'entraînement est à ~74 %
   `PNEUMONIA`. Un modèle qui prédit toujours « malade » obtient une accuracy
   trompeuse. Tout algorithme retenu doit être évalué sur le rappel et l'AUC,
   pas sur l'accuracy seule.
3. **Contrainte « from-scratch ».** Le sujet impose une implémentation sans
   bibliothèque d'apprentissage de haut niveau. Cela exclut PyTorch /
   TensorFlow / scikit-learn pour les modèles eux-mêmes (voir
   [Décisions transverses](#décisions-transverses)) et fixe le plafond de
   complexité raisonnablement atteignable à la main.

Critère de lecture pour chaque algorithme : *rôle → forces → faiblesses →
complexité → adéquation médicale → alternative écartée → verdict*.

---

## 1. Régression Logistique — *référence, écartée comme modèle final*

**Code :** `src/models/baseline.py`. **Complexité :** entraînement `O(n·d)` par
époque, inférence `O(d)` avec `d = 4096` pixels.

| | |
|---|---|
| **Rôle** | Plancher de performance. Tout modèle plus complexe doit faire mieux, sinon sa complexité n'est pas justifiée. |
| **Forces** | Triviale (~50 lignes), inférence instantanée, **interprétabilité maximale** : les 4096 poids se réorganisent en image 64×64 et montrent littéralement les pixels qui pèsent. |
| **Faiblesses** | Frontière de décision linéaire ; le `flatten` détruit la structure spatiale ; plafonne à ~73–75 % d'accuracy avec un **rappel `NORMAL` mesuré à 0,45** — inacceptable cliniquement seul. |
| **Adéquation médicale** | Faible comme modèle final, mais précieuse comme *garde-fou* : sa matrice de confiance par pixel sert de contrôle de cohérence (« le modèle regarde-t-il les poumons ou les marqueurs de l'image ? »). |
| **Alternative écartée** | **SVM linéaire** — frontière de même nature, mais sans la lecture probabiliste de la sigmoïde ni le gradient fermé `(ŷ − y)·x` qui rend la LR implémentable en quelques lignes. Gain nul pour un coût d'implémentation supérieur. |
| **Verdict** | ✅ **Retenue comme référence**, ❌ **écartée comme modèle de production** : un classifieur linéaire ne capture pas des opacités locales. |

---

## 2. MLP — *étape intermédiaire, écartée comme modèle final*

**Code :** `src/models/mlp.py`. **Complexité :** `O(n·d·h)` par époque,
`h` = taille cachée (16 par défaut, jusqu'à 128). ~66 K paramètres.

| | |
|---|---|
| **Rôle** | Mesurer ce qu'apporte la **non-linéarité** seule, sans encore exploiter la 2D. |
| **Forces** | +~9 points d'accuracy sur la LR (mesuré : sigmoïde 0,795 / ReLU 0,812) ; permet d'illustrer un vrai choix d'ingénierie — l'activation. La ReLU laisse passer des gradients plus larges que la sigmoïde (atténuée par `a(1−a) ≤ 0,25`), d'où la règle **diviser le `lr` par ~5** pour éviter la divergence. |
| **Faiblesses** | Le `flatten` reste un handicap : **aucune invariance par translation** ; sur 4096 features bruts, surapprentissage rapide sur un petit dataset. |
| **Réduction de dimension** | Variante avec **PCA en amont** (`src/dataset/pca.py`, 4096 → 100, **92,65 % de variance** conservée) : moins de paramètres, entraînement plus rapide, régularisation implicite. |
| **Adéquation médicale** | Moyenne : meilleur rappel que la LR mais toujours aveugle à la position des lésions. |
| **Alternative écartée** | **Random Forest / Gradient Boosting** sur pixels aplatis — robustes au déséquilibre mais tout aussi aveugles à la structure spatiale, et hors périmètre « from-scratch » raisonnable (un GBM correct à la main est plus coûteux qu'un MLP). |
| **Verdict** | ✅ **Retenu comme jalon pédagogique** (effet activation + effet PCA), ❌ **écarté comme modèle final**. |

---

## 3. CNN — *modèle retenu pour la production*

**Code :** façade `src/models/cnn/`, backends `cnn/core/` (Python/numpy) et
`cnn/numba/` (CUDA). **Complexité d'une couche conv :**
`O(N · C_out · C_in · K² · H_out · W_out)` — c'est ce coût qui motive le backend GPU.

| | |
|---|---|
| **Rôle** | Le seul modèle qui exploite la **structure 2D**. Un filtre appris détecte le même motif où qu'il soit dans l'image (**invariance par translation**), le pooling le rend robuste aux petits décalages. |
| **Forces** | Modélise les motifs locaux pertinents (opacités, réticulations) ; avec augmentation + rééquilibrage, vise >90 % d'accuracy avec un bon rappel `PNEUMONIA` ; les filtres conv sont visualisables (notebook 05). |
| **Faiblesses** | Très lent en Python pur ; plus de paramètres ⇒ besoin d'augmentation pour ne pas surapprendre ; moins directement interprétable que la LR. |
| **Optimisations implémentées** | Initialisation He/Xavier, mini-batch, **early stopping** sur la perte de validation, décroissance du `lr`, softmax max-soustrait et dérivées fusionnées (stabilité numérique), routage du gradient au `argmax` pour le max-pool. *Choix assumé : SGD simple, sans momentum/Adam ni dropout/L2 — cohérent avec le périmètre from-scratch ; la régularisation passe par l'augmentation et l'early stopping.* |
| **Adéquation médicale** | **La meilleure** : l'invariance par translation correspond à la réalité clinique (une opacité n'est pas toujours au même endroit), et la robustesse spatiale est mesurée explicitement (notebook 11). |
| **Alternative écartée** | **Transfer learning (ResNet/VGG pré-entraînés)** — état de l'art en pratique, mais **interdit par la contrainte from-scratch** et contraire à l'objectif pédagogique (comprendre la rétropropagation conv plutôt que charger des poids ImageNet). Écarté par contrainte, pas par performance. |
| **Verdict** | ✅ **Retenu comme modèle de production.** |

---

## 4. Cascade hiérarchique — *retenue pour le 3-classes, sous réserve*

**Code :** `src/models/hierarchical.py`. Deux binaires en série : `NORMAL vs
PNEUMONIA`, puis `VIRUS vs BACTERIA`. Décomposition probabiliste exacte
(`P(VIRUS) = P(pneu)·P(virus|pneu)`, les trois sommes à 1).

| | |
|---|---|
| **Rôle** | Répondre au bonus « virus vs bactérie » en suivant le **raisonnement médical naturel** (« est-ce malade ? si oui, quel type ? »). |
| **Forces** | Le second étage se **spécialise** sur la distinction fine virus/bactérie ; architecture **modulaire** (un étage ré-entraînable indépendamment). |
| **Faiblesses** | **Erreurs cumulées** : un échec de l'étage 1 est irrattrapable ; deux passes forward ; deux checkpoints à gérer. |
| **Alternative écartée** | **Softmax 3-classes « à plat »** (`CNN flat`, `output_size=3`) — une seule passe, plus simple à déployer, mais ne spécialise pas la distinction virus/bactérie. Conservé comme **comparaison** (notebook 06) plutôt que comme rival écarté : le choix cascade-vs-plat doit être tranché par les chiffres, pas a priori. |
| **Verdict** | ⚠️ **Retenue pour la tâche 3-classes, à confirmer** par la comparaison exécutée cascade vs plat (cf. TODO notebook 06/08). |

---

## 5. Self-Organizing Map — *bonus exploratoire, hors décision finale*

**Code :** `src/models/som.py`, CLI `scripts/train_som.py`. Kohonen non
supervisé, label majoritaire par BMU, décroissance exponentielle `lr`/`sigma`.

| | |
|---|---|
| **Rôle** | Vérifier, **sans labels**, si les images se regroupent naturellement par classe — un contrôle de séparabilité du dataset. |
| **Forces** | Projection topologique **interprétable** (U-matrix, cartes de hits, notebook 10) ; ne demande pas d'étiquettes pour l'entraînement. |
| **Faiblesses** | Non discriminant par construction ; sensible à l'initialisation et à la taille de carte ; n'optimise aucune métrique médicale. |
| **Verdict** | ✅ **Retenu comme bonus exploratoire**, ❌ **hors du choix de production** : il éclaire la structure du dataset, il ne diagnostique pas. |

---

## Décisions transverses

### From-scratch (numpy) plutôt que PyTorch / TensorFlow / scikit-learn
**Contrainte de sujet** + objectif pédagogique : implémenter la rétropropagation
à la main force la compréhension du gradient, des activations et du pooling.
Conséquence assumée : pas de momentum/Adam, pas de dropout — la performance
brute est sacrifiée à la maîtrise du mécanisme. Justifie aussi l'absence de
transfer learning (§3).

### Numba/CUDA plutôt que CuPy ou JAX
Le coût `O(K²·C·H·W)` des convolutions rend le Python pur impraticable
(heures/époque). Numba `@cuda.jit` réécrit les 5 couches pour un gain ~10×–100×
**sans réécrire l'algorithme** dans une API tierce. CuPy n'est pas épinglé comme
dépendance ferme car le mauvais wheel CUDA casse l'environnement
(`requirements.txt`, lignes 26-35) ; il reste un 4ᵉ backend optionnel.

### PCA plutôt que LDA / t-SNE
PCA (`np.linalg.eigh` sur la covariance, from-scratch) sert **deux** objectifs :
compression d'entrée du MLP (4096 → 100, 92,65 % de variance) et accélération.
LDA est supervisée et limitée à `C−1` axes (1 ici, trop pauvre) ; t-SNE est une
technique de **visualisation** non inversible, inadaptée comme prétraitement
d'entraînement. PCA est le seul des trois utilisable comme étape de pipeline
reproductible et sauvegardable.

---

## Synthèse du choix final

| Algorithme | Capacité spatiale | Coût | Rôle dans le projet | Verdict |
|---|---|---|---|---|
| Régression Logistique | ❌ linéaire | Faible | Référence + garde-fou interprétable | Écartée (finale) |
| MLP (+PCA) | 🟡 non-linéaire | Moyen | Jalon activation / réduction | Écarté (finale) |
| **CNN** | ✅ invariance translation | Élevé | **Modèle de production** | **Retenu** |
| Cascade hiérarchique | ✅ + spécialisation | 2× CNN | Tâche 3-classes | Retenue, à confirmer |
| CNN 3-classes plat | ✅ | Élevé | Comparaison du 3-classes | Comparé |
| SOM | 🟡 topologique | Moyen | Bonus exploratoire non supervisé | Hors décision |

**Modèle de production retenu : le CNN.** Il est le seul à exploiter la
structure 2D des radiographies, le seul dont la robustesse spatiale est mesurée,
et le seul compatible avec l'exigence médicale d'un rappel `PNEUMONIA` élevé une
fois augmentation + rééquilibrage appliqués. La LR et le MLP restent au dossier
comme **preuve du gain de complexité** (chaque palier doit battre le précédent),
la cascade traite le bonus 3-classes, le SOM éclaire la structure du dataset.
Le choix est validé par la métrique de sélection (rappel puis AUC), pas par
l'accuracy brute.
