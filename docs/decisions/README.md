# Architecture Decision Records (ADR)

> Ce dossier contient les décisions structurantes du projet, une par fichier,
> dans le format ADR (Architecture Decision Record).

## Format d'un ADR

```markdown
# ADR-NNN — Titre court

## Statut
Proposé | Accepté | Déprécié | Remplacé par ADR-XXX

## Contexte
Quel problème on cherche à résoudre, quelles contraintes pèsent.

## Décision
Le choix retenu.

## Conséquences
Ce qui devient plus facile, ce qui devient plus difficile, ce qui change
ailleurs dans le projet.

## Alternatives considérées
Brièvement les options qu'on a écartées et pourquoi.
```

## ADRs

| Numéro | Titre | Statut |
|---|---|---|
| [ADR-001](ADR-001-from-scratch.md) | From-scratch (pas de PyTorch / TensorFlow) | ✅ Accepté |
| [ADR-002](ADR-002-algorithmes.md) | 5 algorithmes : LR, MLP, CNN, cascade, SOM | ✅ Accepté |
| [ADR-003](ADR-003-poo.md) | POO : le code dur dans `src/`, les notebooks orchestrent | ✅ Accepté |
| [ADR-004](ADR-004-mnist-validation.md) | MNIST en validation intermédiaire pour le CNN | ✅ Accepté |
| [ADR-005](ADR-005-fastapi-sse.md) | FastAPI + SSE plutôt que WebSocket / polling | ✅ Accepté |
| [ADR-006](ADR-006-react-feature-based.md) | React feature-based plutôt que composants plats | ✅ Accepté |
| [ADR-007](ADR-007-json-persistence.md) | Checkpoints JSON versionnés plutôt que pickle | ✅ Accepté |
| [ADR-008](ADR-008-gpu-numba-cupy.md) | Accélération GPU : Numba visé, CuPy opérationnel (Python 3.13+) | ✅ Accepté |
