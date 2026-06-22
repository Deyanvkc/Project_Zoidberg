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

## ADRs prévus

| Numéro | Titre | Statut |
|---|---|---|
| ADR-001 | From-scratch (pas de PyTorch / TensorFlow) | À écrire |
| ADR-002 | 3 algorithmes : LR, MLP, CNN | À écrire |
| ADR-003 | POO partout | À écrire |
| ADR-004 | MNIST en validation intermédiaire pour le CNN | À écrire |
| ADR-005 | FastAPI + SSE plutôt que WebSocket / polling | À écrire |
| ADR-006 | React feature-based plutôt que composants plats | À écrire |
| ADR-007 | Format JSON `format_version: 2` plutôt que pickle | À écrire |
| ADR-008 | Numba/CUDA plutôt que CuPy ou JAX | À écrire |
