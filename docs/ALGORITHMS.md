# Algorithmes — vue pédagogique

> Ce document sera complété par **EPIC 7**. Vue ML pédagogique sur les
> trois algorithmes du projet, avec schémas et formules.

## 1. Régression Logistique (baseline)

À compléter : intuition, math, pseudocode, limites.

## 2. MLP — Multi Layer Perceptron

À compléter : intuition, math, backpropagation pas-à-pas, choix d'architecture.

## 3. CNN — Convolutional Neural Network

À compléter : intuition (invariance par translation), math des conv/pool, choix de filter sizes.

## Comparaison synthétique

| Critère | Régression Logistique | MLP | CNN |
|---|---|---|---|
| Capacité | Linéaire | Non-linéaire | Non-linéaire + invariance translation |
| Paramètres | ~4 K | ~66 K | ~À calculer selon archi |
| Coût d'entraînement | Faible | Moyen | Élevé (justifie GPU) |
| Adapté aux images ? | ❌ | 🟡 | ✅ |

Voir aussi `RECAP.md` § 3 pour la version technique détaillée.
