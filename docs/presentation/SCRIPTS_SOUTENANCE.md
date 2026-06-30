# Scripts de soutenance — ZOIDBERG 2.0

> Scripts **mot-à-mot** pour la soutenance (~1 h : ~40 min slides · 10 min démo · 10 min Q&R).
> Jury mixte **IA/data + médical** → chaque concept clé est dit en *double lecture*.
> Les chiffres (83 %, 96 %, rappels…) sont ceux des `report/*.json` ; à reconfirmer après le dernier ré-entraînement.

## Répartition & timing

| Partie | Slides | Présentateur | Durée |
|---|---|---|---|
| Ouverture (titre · hook · objectifs) | 1-3 | **Ziad** | ~3 min |
| Les données | 4-11 | **Deyan** | ~8 min |
| Méthodo · architecture · MLP · PCA · outils | 12-18 | **Lazaro** | ~7 min |
| Algorithmes & CNN | 19-28 | **Pierre Arthur** | ~10 min |
| Résultats honnêtes | 29-32 | **Ziad** | ~5 min |
| Dashboard & démo live | 33-34 | **Pierre Arthur** | ~10 min |
| Clôture (versioning · barème · bilan · merci) | 35-38 | **Ziad** | ~4 min |

**Règle d'or orateur :** une idée par slide, on regarde le jury (pas l'écran), on assume le 83 % comme une **force d'honnêteté**.

---

## ACT 0 — Ouverture · **Ziad**

**Slide 1 — ZOIDBERG 2.0**
> « Bonjour, et merci de nous recevoir. Nous sommes Lazaro, Pierre Arthur, Deyan et moi-même Ziad, et nous présentons **ZOIDBERG 2.0** : un outil de détection assistée de la pneumonie à partir de radiographies thoraciques. Tout a été codé *from-scratch*, en NumPy. Laissez-moi commencer par *pourquoi* ce projet compte. »

**Slide 2 — Le coût d'une erreur**
> « Imaginez deux erreurs. Première erreur : on dit à un patient sain qu'il a une pneumonie — il fait un examen de plus, désagréable mais sans gravité. Deuxième erreur : on rate une vraie pneumonie — et là, le patient rentre chez lui sans traitement. Ces deux erreurs n'ont **pas le même coût**. Pour un médecin, rater un malade est inacceptable. Pour nous, ingénieurs, ça veut dire une chose très concrète : on n'optimise **pas** la précision globale, on optimise d'abord le **rappel** — la capacité à ne rater aucun malade. Toute notre démarche découle de ce principe. »

**Slide 3 — Problème & objectifs**
> « Concrètement : on travaille sur le jeu *Chest X-Ray* de Kaggle, près de 5 900 radiographies. La contrainte du sujet est forte — **tout from-scratch en NumPy**, pas de PyTorch, pas de TensorFlow, pas de scikit-learn pour les modèles. Nos objectifs : explorer cinq algorithmes, les comparer **honnêtement**, et livrer un outil réellement démontrable. Deyan va d'abord vous présenter les données. »

---

## ACT 1 — Les données · **Deyan**

**Slide 4 — Le dataset**
> « Merci Ziad. Voici notre matière première : 5 856 radios thoraciques en niveaux de gris. Premier point crucial : le jeu est **déséquilibré** — environ 74 % de cas de pneumonie, 26 % de cas normaux. Et il y a en réalité trois classes : normal, pneumonie **virale**, et pneumonie **bactérienne**. Pour un clinicien, ce sont de vraies radios ; pour un ingénieur, ce déséquilibre est un piège — j'y reviens tout de suite. »

**Slide 5 — EDA : répartition par split**
> « On commence toujours par regarder les données. Ce graphique montre la répartition des classes dans chaque ensemble. Le déséquilibre est partout. Pourquoi c'est un piège ? Parce qu'un modèle paresseux qui répondrait *toujours* "pneumonie" aurait déjà **74 % de bonnes réponses** sans rien comprendre. C'est exactement pour ça que l'accuracy seule nous mentirait. »

**Slide 6 — EDA : résolutions & échantillons**
> « On a aussi profilé les images : des résolutions très variables — médiane autour de 1300 par 900 pixels — et des intensités hétérogènes. À droite, des exemples réels de chaque classe. Conséquence d'ingénierie : il faut **redimensionner** tout le monde à une taille commune avant d'entraîner quoi que ce soit. »

**Slide 7 — Profiling & nettoyage**
> « Le nettoyage : on convertit tout en niveaux de gris, on redimensionne, on filtre les fichiers illisibles ou cachés, et on détecte les sous-types viral/bactérien à partir des noms de fichiers. On a aussi un inventaire complet — dimensions min, max, moyenne, médiane, résolutions fréquentes. Bref, on sait exactement ce qu'on entraîne. »

**Slide 8 — Le split en 3 ensembles**
> « On sépare en trois : entraînement, validation, test. Petit piège : le jeu de validation *officiel* de Kaggle ne contient que **16 images** — trop peu pour être fiable. Donc on en recrée un, stratifié, à 15 % du train. Le test officiel, lui, reste **réservé** : on n'y touche qu'à la toute fin. Et — très important — ce découpage se fait **avant** toute augmentation : aucune image augmentée ne peut fuiter du train vers le test. »

**Slide 9 — Normalisation des pixels**
> « Avant d'entraîner, on normalise : chaque pixel passe de 0–255 à 0–1, simplement en divisant par 255. Pourquoi ? Des valeurs brutes trop grandes saturent la sigmoïde et font diverger l'entraînement. En normalisant, on conditionne mieux le problème, et le modèle converge en **beaucoup moins** d'époques. C'est vérifié par nos tests automatiques. »

**Slide 10 — Augmentation médicalement sûre**
> « Pour rendre le modèle robuste, on augmente artificiellement les données : rotations, zooms, translations, variations de luminosité et de contraste. Mais attention — un point que le jury médical appréciera : on **s'interdit le miroir**. Retourner une radio gauche-droite déplacerait le cœur du mauvais côté : l'image deviendrait anatomiquement impossible. C'est codé en dur comme **interdit**. On augmente, mais on respecte l'anatomie. »

**Slide 11 — Création de données en masse & persistance**
> « On a aussi un **script** qui génère en lot des milliers d'images augmentées sur disque : le train passe de 5 200 à 7 750 images, parfaitement équilibrées. Et tout résultat d'entraînement est **sauvegardé en JSON** — on peut recharger n'importe quel modèle sans le ré-entraîner. Lazaro va maintenant vous expliquer *comment* tout ça s'articule. »

---

## ACT 2 — Méthodologie, architecture & MLP · **Lazaro**

**Slide 12 — La démarche from-scratch**
> « Merci Deyan. Le cœur de notre projet, c'est le *from-scratch*. Rétropropagation, convolution, PCA, métriques — tout est codé à la main, en NumPy. Pourquoi s'imposer ça ? Parce que l'objectif pédagogique n'est pas d'appeler `model.fit()`, mais de **comprendre ce qui se passe dedans**. La seule exception : on utilise scikit-learn comme **oracle** — uniquement pour *vérifier* que nos métriques maison donnent les mêmes chiffres que la référence. Jamais pour entraîner. »

**Slide 13 — Architecture du projet**
> « Côté organisation : `src/` contient le cœur réutilisable, `cnn/` notre réseau convolutif, `apps/` le dashboard, et `notebooks/` douze notebooks qui **orchestrent** le tout. La règle : le code dur vit dans `src/`, les notebooks racontent l'histoire. Ça garde le projet testable et lisible. »

**Slide 14 — Le pipeline de traitement**
> « Tout passe par un **pipeline** : prétraitement, découpage, augmentation, entraînement, évaluation — automatisé et reproductible. Mêmes graines aléatoires, mêmes résultats à chaque exécution. C'est ce qui rend nos chiffres défendables : ils sont **reproductibles**. »

**Slide 15 — Train-Val-Test & cross-validation**
> « Deux procédures complémentaires. La première : on règle les hyperparamètres sur la **validation**, et on n'évalue qu'**une seule fois** sur le test réservé — pour ne pas tricher. La seconde : une **validation croisée** en 5 plis, pour mesurer la *stabilité* du modèle. Et surtout, on **compare** les deux. Pour un ingénieur : la validation croisée mesure la variance, le split mesure la généralisation — les deux racontent des choses différentes. »

**Slide 16 — Réduction de dimension — PCA**
> « Une image 64×64, c'est 4096 dimensions — beaucoup, et bruité. Notre **PCA**, codée à la main, projette ça sur 100 composantes principales tout en conservant **92,6 %** de l'information. Elle est ajustée *sur le train seul* — encore une fois, pas de fuite. On l'utilise pour le MLP et la carte auto-organisatrice. »

**Slide 17 — Outils & reproductibilité**
> « Côté outils : NumPy pour le calcul, Pillow pour les images, pandas pour les tableaux, matplotlib et seaborn pour les graphiques — cinq bibliothèques, chacune à sa place. scikit-learn reste cantonné à l'oracle de validation. Et la reproductibilité est assurée : graines fixées, checkpoints JSON, métriques versionnées, et huit *ADRs* qui documentent chaque décision. »

**Slide 18 — Le MLP — intuition**
> « Premier vrai modèle d'apprentissage : le perceptron multicouche. Une couche cachée, une sortie. L'idée — sans une ligne de code — : le réseau fait une prédiction, mesure son erreur, et **ajuste ses poids** pour la réduire, encore et encore. C'est la rétropropagation. On l'a vectorisé en NumPy pour qu'il reste rapide. Pierre Arthur va maintenant vous emmener vers les modèles plus puissants. »

---

## ACT 3 — Algorithmes & le CNN · **Pierre Arthur**

**Slide 19 — La gradation des 5 modèles**
> « Merci Lazaro. Notre stratégie n'est pas de choisir un modèle au hasard, mais de construire une **échelle**. Et attention — ce n'est **pas** une échelle d'accuracy : sur le test officiel, la régression logistique fait même un tout petit peu mieux que le CNN. Ce que chaque étage ajoute, c'est une **capacité** que le précédent n'a pas : la non-linéarité (MLP), la **structure spatiale et l'invariance** (CNN), le **sous-typage 3 classes** (cascade), et l'**exploration non supervisée** (SOM). On va du plus simple et interprétable au plus spécialisé. »

**Slide 20 — Baseline — Régression Logistique**
> « On commence par la régression logistique. Son intérêt : elle est **interprétable**. Quand on affiche ses poids appris, ils se réorganisent littéralement en une image 64×64 — on *voit* quelles zones la décision regarde. Et surprise : à 64×64, bien entraînée et équilibrée, elle atteint déjà ~84 %. Une baseline étonnamment solide — qui place la barre haut pour les modèles suivants. »

**Slide 21 — Le CNN — notre modèle retenu**
> « Voici **notre meilleur modèle, celui qu'on retient** : le réseau convolutif. Convolution, ReLU, pooling, couche dense. Techniquement, on calcule la convolution efficacement par *im2col* plus un seul produit matriciel. Pourquoi lui ? Parce qu'il est le seul à exploiter la **structure 2D** de l'image et l'invariance par translation — une opacité reste une opacité, où qu'elle soit dans le poumon. »

**Slide 22 — CNN — étude d'ablation**
> « Qu'est-ce qui fait gagner le CNN ? Cette étude d'ablation le montre. Sans rien : ~74 %. En ajoutant l'augmentation et l'équilibrage : ~83 %. Mais le chiffre le plus parlant n'est pas l'accuracy — c'est le **rappel sur la classe NORMAL**, qui passe de 0,32 à 0,60. Autrement dit : on apprend enfin à reconnaître les cas sains, qui étaient minoritaires. »

**Slide 23 — Tuning & optimisation**
> « On ne laisse rien au hasard. Sur le MLP, on balaie la taille de couche cachée — 16, 32, 64 — et on compare les activations. Sur le CNN : décroissance du *learning rate*, *early-stopping*, sélection du meilleur epoch, et réglage du **seuil de décision** pour viser un rappel cible. Et côté *feature engineering* : PCA, augmentation, équilibrage, normalisation. Chaque choix est mesuré, pas deviné. »

**Slide 24 — Cascade hiérarchique**
> « Pour les trois classes, on a une idée élégante : une **cascade** à deux étages. Étage 1 : normal contre pneumonie. Étage 2, seulement si pneumonie : viral contre bactérien. Résultat : le rappel sur les cas *viraux* passe de 0,36 à **0,80**. Pour le médecin, ça compte vraiment — viral ou bactérien, le traitement n'est pas le même. »

**Slide 25 — SOM — clustering non supervisé (bonus)**
> « En bonus, une carte auto-organisatrice. Elle range les radios sur une grille 2D **sans jamais voir les étiquettes**. Et ce qu'elle révèle est parlant : normal et pneumonie se **séparent** nettement, tandis que viral et bactérien se **mélangent**. Ça confirme visuellement, sans supervision, que le sous-typage est une tâche bien plus fine. »

**Slide 26 — Le choix par la métrique**
> « Comment on choisit le bon modèle ? Pas sur l'accuracy. D'abord le **rappel pneumonie** — encore le coût du faux négatif. Ensuite le F1 macro, le ROC-AUC qui est indépendant du seuil, et la matrice de confusion. Toutes ces métriques, on les a codées nous-mêmes — et validées contre scikit-learn. Le bon modèle, c'est celui qui *détecte*, pas celui qui a la plus belle accuracy. »

**Slide 27 — GPU — où l'accélération compte**
> « Un mot sur la performance. On accélère sur GPU, via CuPy — mais **seulement** le CNN et la cascade, là où le calcul est lourd : la convolution. Deux minutes sur une RTX 3050. Le MLP, la baseline et la SOM restent sur CPU : leur calcul est léger, déjà rapide une fois vectorisé. On met la puissance là où elle sert, pas partout. »

**Slide 28 — Comparaison des modèles — le CNN gagne**
> « Voici le verdict, tous modèles confrontés sur le même protocole. Le **CNN domine** — en rappel pneumonie et en robustesse. C'est lui qu'on retient pour la détection. Maintenant, le point le plus important — et le plus honnête — de cette soutenance. Ziad. »

---

## ACT 4 — Résultats honnêtes · **Ziad**

**Slide 29 — 83 % vs 96 % — l'honnêteté scientifique · Ziad**
> *(Ziad : c'est LE moment fort — ralentir, regarder le jury, assumer le chiffre avec fierté.)*
> « Vous allez nous demander : "pourquoi 83 %, et pas 95 % comme dans la littérature ?" Voici la réponse rigoureuse. Il y a **deux protocoles** qui mesurent deux choses différentes. Sur le split **officiel** de Kaggle — dont le test est volontairement *décalé* — on fait **83 %**. Sur un re-split *in-distribution*, avec un ensemble de trois CNN à 96×96, on monte à ~**96 %**. Les 95-98 % qu'on lit partout sont presque toujours obtenus sur un re-split, ou avec du *transfer learning* — qui nous est interdit. Nous, on rapporte **les deux chiffres**. C'est ça, la démarche scientifique honnête — et c'est notre fierté. »

**Slide 30 — La vraie détection · Ziad**
> « Et voici ce qui compte vraiment, cliniquement. Au seuil par défaut, le **rappel pneumonie** est déjà à **0,96** ; en ajustant le seuil pour viser notre cible de 0,97, il grimpe à **0,98** — et en in-distribution aussi. Surtout : le "83 %" n'est pas plombé par des pneumonies ratées, **il n'y en a que 14** — il est plombé par des **faux positifs** sur des cas normaux. Or rappelez-vous le coût des erreurs : c'est exactement le compromis qu'on **voulait** pour un outil de dépistage. On ne rate quasiment aucun malade. »

**Slide 31 — Analyse des échecs · Ziad**
> « On assume aussi nos erreurs. Sur le test, au seuil par défaut : **94 faux positifs** contre seulement **14 faux négatifs**. Ce déséquilibre n'est pas un défaut — c'est la **conséquence directe** de notre priorité au rappel. On préfère, et de loin, alerter à tort que laisser passer une vraie pneumonie. »

**Slide 32 — Validation croisée vs split · Ziad**
> « Dernier garde-fou : la validation croisée en 5 plis confirme nos conclusions — faible écart-type entre les plis, donc un modèle **stable**, pas un coup de chance sur un découpage favorable. Nos chiffres tiennent. Pierre Arthur va maintenant vous le montrer **en direct**. »

---

## ACT 5 — Dashboard & démo live · **Pierre Arthur**

**Slide 33 — Le dashboard**
> « Tout ce qu'on vient de décrire, on l'a rendu **utilisable**. Un dashboard : une API FastAPI, une interface React, l'entraînement diffusé en direct. Cinq modèles entraînables, les checkpoints rangés par famille, une page Architecture, une galerie d'analyses. Passons à la démo. »

**Slide 34 — Démo live** *(script du présentateur — à faire pendant la manip)*
> 1. **Prédiction** : « Je charge une vraie radio… et voici la probabilité de pneumonie, avec le seuil de décision. C'est ça, le produit final. »
> 2. **Entraînement live** : « Je lance un entraînement du CNN sur le GPU — vous voyez la perte descendre et l'accuracy monter, en temps réel. »
> 3. **Architecture** : « Ici, les filtres réellement appris par le CNN — on *voit* ce que le réseau regarde. »
> 4. **Multi-modèles** : « Et tous nos modèles, rangés par famille, rechargeables instantanément. »
>
> *(Plan B si problème technique : basculer sur les captures/GIF de la slide-secours.)*

---

## ACT 6 — Clôture · **Ziad**

**Slide 35 — Versioning & démarche**
> « Merci Pierre Arthur. Quelques mots sur notre façon de travailler. Git, avec des branches par fonctionnalité, des pull requests, près de 100 commits à six contributeurs, des messages clairs, un `.gitignore` propre — données et secrets exclus du dépôt. Et huit *ADRs* qui tracent chaque décision technique. Tout est reproductible. »

**Slide 36 — Couverture du barème**
> « Pour être transparents avec le jury, voici comment on couvre les attendus : côté **données**, le split en trois, l'augmentation, la création en masse, la persistance ; côté **outils**, cinq bibliothèques plus l'oracle ; côté **procédés**, profiling, nettoyage, validation croisée, normalisation, pipelines ; côté **algorithmes**, cinq modèles comparés, le tuning, la PCA, l'optimisation. Et bien sûr les notebooks, les visualisations, le versioning et l'argumentation. »

**Slide 37 — Bilan & perspectives**
> « En résumé : une chaîne complète d'apprentissage, *from-scratch*, honnête et démontrable. Notre CNN détecte la pneumonie avec un rappel entre 0,96 et 0,98 selon le seuil. Et on **continue d'entraîner** pour pousser les chiffres plus haut. Notre conviction tient en une phrase : pour un outil médical, la **détection** prime sur l'accuracy. »

**Slide 38 — Merci & Questions**
> « Merci de votre attention. Nous sommes prêts pour vos questions. »

---

## Annexe — Questions probables (réponses prêtes)

*(Reprises de `docs/GUIDE_SOUTENANCE.md` §6 — à garder en tête, slides-secours disponibles.)*

- **« Pourquoi 83 % et pas 95 % ? »** → Split officiel = test décalé ; in-distribution ~96 % ; rappel pneumonie 0,96 (split) à 0,98 (in-distribution / seuil ajusté).
- **« Pourquoi pas de réseau pré-entraîné ? »** → Interdit par la contrainte from-scratch ; objectif = comprendre la rétropropagation.
- **« Comment évitez-vous la fuite de données ? »** → Split *avant* augmentation/oversampling ; validation jamais augmentée ; PCA fittée sur le train seul.
- **« La cascade est-elle meilleure que le softmax 3 classes ? »** → Pas en accuracy brute, mais en macro-F1 et surtout en rappel VIRUS (0,36 → 0,80).
- **« Pourquoi la régression logistique est-elle si proche du CNN ? »** → À 64×64 une LR atteint ~84 % ; le CNN gagne sur la robustesse spatiale et l'extensibilité (cascade).
- **« Reproductibilité ? »** → Seeds fixés, checkpoints JSON, métriques committées, rapport auto-généré.
- **« Quelle métrique pour un usage médical ? »** → Rappel pneumonie d'abord, puis F1 macro, ROC-AUC en contrôle.
- **« Tous les modèles utilisent-ils le GPU ? »** → Non : GPU pour CNN/Cascade (convolution lourde) ; MLP/Baseline/SOM en CPU (calcul léger, vectorisé).
