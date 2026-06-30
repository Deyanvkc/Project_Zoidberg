# Contribuer au projet

> Convention de branches, workflow de PR, style de code, comment ne pas
> casser l'historique de tes coéquipiers.

Pour la liste des commandes, voir [`USAGE.md`](./USAGE.md).
Pour l'installation, voir [`INSTALL.md`](./INSTALL.md).

---

## 1. Le tronc et les branches

### 🌳 Tronc actif : `develop`

C'est la branche **vivante** où tout le travail de l'équipe converge. Personne ne push directement dessus — toutes les modifs passent par PR.

```
    develop  ← le tronc, target des PRs
       ↑
   feat/ta-feature   ← ta branche perso, courte durée de vie
```

`main` est consolidé périodiquement depuis `develop` (releases / soutenance).

### 🏷️ Convention de nommage

| Préfixe | Usage | Exemple |
|---|---|---|
| `feat/` | Nouvelle fonctionnalité | `feat/eda-notebook` |
| `fix/` | Correction de bug | `fix/mlp-relu-divergence` |
| `chore/` | Hygiène, refactor non-fonctionnel | `chore/restructure-src` |
| `docs/` | Documentation pure | `docs/usage-guide` |
| `experiment/` | Expérimentation jetable | `experiment/pca-50-components` |

**Règle d'or** : une branche = un sujet. Pas de branche fourre-tout qui vit 3 semaines.

### 🗄️ Branches archivées

Les branches historiques pré-unification sont préservées sous forme de tags `archive/*` :

```bash
git tag -l "archive/*"
git checkout archive/cnn-training-pneumonia-v1   # voir cet état
```

---

## 2. Workflow d'une PR

### Étape 1 — créer ta branche

```bash
git checkout develop
git pull
git checkout -b feat/mon-truc
```

### Étape 2 — coder + tester localement

```powershell
# Modifier les fichiers
# ...

# Lancer la suite de tests
.venv\Scripts\python -m pytest tests/ -q --disable-warnings

# Lancer le dashboard pour vérifier que rien n'est cassé visuellement
npm run dev
```

### Étape 3 — commits atomiques

**Un commit = un changement logique.** Pas de commit fourre-tout type « update stuff ».

```bash
git add <fichiers concernés uniquement>
git commit -m "feat(domaine): ce que ça fait

Détails optionnels sur le pourquoi et les conséquences.
Pourquoi maintenant ? Quel problème ça résout ? Quelles décisions ont été prises ?"
```

Format de message : [Conventional Commits](https://www.conventionalcommits.org/) — voir les exemples dans `git log` du tronc.

### Étape 4 — push + ouvrir la PR

```bash
git push -u origin feat/mon-truc
gh pr create --base develop
```

GitHub CLI ouvre une éditeur pour le titre + description. Voir le template dans `.github/pull_request_template.md`.

### Étape 5 — review + merge

- Au moins 1 review d'un coéquipier avant merge
- Si CI verte (`pytest tests/`), merge avec **« Squash and merge »** par défaut (un seul commit propre dans `develop` plutôt qu'une chaîne fragmentée)
- Pour les très grosses PRs avec un historique soigné, **« Create a merge commit »** est OK

### Étape 6 — cleanup

```bash
git checkout develop
git pull
git branch -d feat/mon-truc
```

GitHub propose aussi un bouton « Delete branch » sur la PR mergée.

---

## 3. Convention de code

### Python

- **Commentaires en français.** Pas d'anglais.
- **Docstrings explicatives** pour les fonctions publiques (paramètres, return, exceptions)
- Type hints quand ils aident la lecture (pas obligatoires partout)
- Imports : standard / tiers / local, séparés par lignes vides
- **From-scratch** : pas de scikit-learn, pas de PyTorch, pas de TensorFlow pour la logique ML. Seules `numpy`, `Pillow`, et `numba` (CUDA) sont autorisées en dépendances de calcul

### TypeScript / React

- **Commentaires en français** également
- Composants en PascalCase, fichiers en kebab-case
- Architecture **feature-based** : `apps/web/src/features/<feature>/{components,lib,hooks}/`
- Types partagés dans `apps/web/src/shared/lib/types.ts`

### Notebooks

- **Titre H1** en première cellule markdown
- **Sommaire** avec liens vers les sections
- **Cellule Setup** qui fixe les seeds et importe ce qu'il faut
- **Sortie sauvegardée** dans `notebooks/outputs/<NN_nom>/` (gitignored)
- Doit être **rerunnable de zéro** : kernel restart → run all → ça marche

### Branches & commits — patterns à éviter

❌ Commits avec des numéros de tickets ou d'EPIC (le projet n'utilise pas Jira/Linear)
❌ Vocabulaire AI / corporate (« leverage », « enable », « optimize for X »)
❌ Commits qui mélangent doc + code + tests dans un même blob
❌ `git push --force` sur une branche partagée
❌ `git reset --hard` sans backup

---

## 4. Avant de push — checklist

- [ ] Les tests passent : `pytest tests/ -q`
- [ ] Le code compile : `python -m py_compile <fichiers>`
- [ ] Pas de print de debug oubliés
- [ ] Pas de credentials / paths absolus committés
- [ ] Les commentaires sont en français
- [ ] Le commit message décrit le **pourquoi**, pas seulement le **quoi**

---

## 5. Cas particuliers

### Modification d'un notebook

Les notebooks Jupyter contiennent les outputs d'exécution dans le JSON. Pour des diffs propres, **strip les outputs avant de commit** :

```bash
.venv\Scripts\jupyter nbconvert --clear-output --inplace notebooks/05_cnn.ipynb
```

Ou via l'extension VSCode Jupyter : **Clear All Outputs** avant `git add`.

### Travail sur plusieurs branches en parallèle

```bash
git stash push -m "wip mon truc"
git checkout autre-branche
# ... bosser ailleurs
git checkout ma-branche
git stash pop
```

### Reprendre une PR cassée

Si ta PR casse `pytest`, tu peux push de nouveaux commits — la PR se met à jour automatiquement.

```bash
# Faire les corrections
git add <fichiers>
git commit -m "fix: ..."
git push
```

### Synchroniser ta branche avec le tronc qui a avancé

```bash
git checkout feat/ma-branche
git fetch origin
git merge origin/develop
# Résoudre les conflits si nécessaires
git push
```

Ou rebase si tu préfères un historique linéaire (et que ta branche n'est pas partagée) :

```bash
git rebase origin/develop
git push --force-with-lease  # AVEC --force-with-lease, pas --force
```

---

## 6. Ressources

- Conventions de commit : https://www.conventionalcommits.org/
- Workflow GitHub Flow : https://docs.github.com/en/get-started/quickstart/github-flow
- Documentation gh CLI : https://cli.github.com/manual/

---

## 7. Qui fait quoi (à compléter par l'équipe)

| Membre | Domaine de prédilection |
|---|---|
| _à remplir_ | _à remplir_ |
| _à remplir_ | _à remplir_ |

Pour les questions techniques rapides, ping le mainteneur du domaine concerné dans la PR via `@username`.
