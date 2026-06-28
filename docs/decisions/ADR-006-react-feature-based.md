# ADR-006 — Frontend React organisé par feature

## Statut
Accepté.

## Contexte
Le dashboard a remplacé l'ancienne interface Gradio (`app_ui.py`) par une
application web React + Tailwind décrite dans `ARCHITECTURE.md`. Cette interface
couvre plusieurs domaines fonctionnels distincts : entraînement live avec flux
SSE, évaluation d'un modèle sauvegardé, prédiction par dessin sur canvas, et
parcours des checkpoints disponibles. Chaque domaine possède ses propres appels
réseau vers le backend FastAPI (`apps/api/main.py`), ses états locaux et ses
composants d'affichage spécifiques.

Une organisation des fichiers par type technique (un dossier `components/`, un
dossier `hooks/`, un dossier `api/` regroupant tous les domaines) faisait courir
le risque d'un couplage fort : un composant d'entraînement et un composant de
prédiction se seraient retrouvés côte à côte sans frontière claire, rendant la
navigation et le repérage difficiles à mesure que le nombre de fonctionnalités
augmente. Il fallait une structure qui isole chaque domaine et permette d'en
ajouter ou d'en retirer un sans effet de bord sur les autres.

## Décision
Le frontend est découpé en modules par feature sous
`apps/web/src/features/` :

- `apps/web/src/features/train/` — client API d'entraînement, hook SSE
  (`/api/train/events`), UI de la section entraînement.
- `apps/web/src/features/evaluate/` — appel `/api/evaluate` et UI d'évaluation.
- `apps/web/src/features/predict/` — appel `/api/predict`, canvas de dessin et UI.
- `apps/web/src/features/checkpoints/` — appel `/api/checkpoints` et sélecteur
  de modèle partagé.
- `apps/web/src/features/data/` — aperçu des données d'entraînement.

Chaque feature encapsule son client API, ses hooks et ses composants. Les
primitives transverses sont mutualisées hors des features :

- `apps/web/src/shared/ui/` — composants réutilisables de style shadcn
  (`Button`, `Card`, `Input`, etc.).
- `apps/web/src/shared/lib/` — client HTTP et types partagés.

La composition se fait dans `apps/web/src/pages/` (page dashboard) et le point
d'entrée reste `apps/web/src/main.tsx` avec les providers de `apps/web/src/app/`.
Le chemin du modèle actif est un état partagé entre features (sélectionné dans
`checkpoints`, consommé par `evaluate` et `predict`).

## Conséquences
- Chaque feature isole son client API, son UI et ses hooks : la frontière est
  matérialisée par le dossier, ce qui facilite la lecture et l'attribution des
  responsabilités.
- Ajouter ou retirer une feature se fait par ajout/suppression d'un dossier sous
  `features/`, sans toucher aux autres domaines.
- Le chemin de modèle actif, partagé, reste le seul point de couplage explicite
  entre features ; il transite par `shared/`.
- Les primitives `shared/ui` évitent la duplication visuelle d'une feature à
  l'autre et garantissent la cohérence du système visuel.
- Coût : une convention à tenir (ne pas importer d'une feature vers une autre,
  passer par `shared/`), à surveiller en revue.

## Alternatives considérées
- **Composants plats regroupés par type** (`components/`, `hooks/`, `api/`
  globaux) : écartée car elle mélange les domaines, crée un couplage fort et
  rend la navigation difficile à l'échelle à mesure que les fonctionnalités
  s'accumulent.
- **Monolithe d'une seule page sans modules** (proche de l'ancien `app_ui.py`
  Gradio) : écartée car illisible et non testable domaine par domaine.
