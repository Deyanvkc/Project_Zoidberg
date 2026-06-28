# ADR-005 — FastAPI + SSE plutôt que WebSocket / polling

## Statut

Accepté.

## Contexte

Le dashboard doit afficher en direct la progression de l'entraînement : perte
par step et par epoch, accuracy de validation, et logs textuels du backend.
Ce flux est purement unidirectionnel, du serveur vers le navigateur : pendant
qu'une session tourne, le client n'a rien à renvoyer en continu, il se contente
de consommer les événements émis par `TrainingManager`
(`apps/api/services/training_manager.py`).

Les seules actions venant du client sont des commandes ponctuelles de contrôle
(démarrer, mettre en pause, arrêter). Elles n'ont pas besoin d'un canal
permanent ni d'une faible latence bidirectionnelle.

Le backend est déjà une application FastAPI (`apps/api/main.py`), avec un front
React/shadcn décrit dans `ARCHITECTURE.md`. Il faut donc un transport simple,
fiable sur une connexion longue, qui se reconnecte tout seul si le réseau
coupe, sans ajouter de pile technique lourde.

## Décision

On utilise les Server-Sent Events (SSE) exposés par FastAPI via une
`StreamingResponse` de type `text/event-stream`.

- Le flux temps réel passe par `GET /api/train/events`
  (`apps/api/main.py`, fonction `stream_training_events`). Le générateur émet
  un `retry: 2000` initial, puis pour chaque événement un bloc
  `id:` / `event:` / `data:` (JSON). Un `event: ping` est envoyé en l'absence
  d'événement pour garder la connexion vivante.
- Chaque événement porte un identifiant entier croissant. Le navigateur
  renvoie automatiquement le dernier id via l'en-tête `Last-Event-ID`, repris
  côté serveur par le paramètre `last_event_id` pour rejouer ce qui a été
  manqué (`manager.wait_for_events(cursor, timeout=...)`).
- Le contrôle de session passe par de simples requêtes POST :
  `POST /api/train/start`, `POST /api/train/pause`, `POST /api/train/stop`,
  l'état courant restant lisible via `GET /api/train/state`.

## Conséquences

- Transport minimal : SSE est du HTTP texte, géré nativement par `EventSource`
  côté navigateur, avec reconnexion automatique et replay par id sans code
  custom.
- Séparation nette : le streaming (lecture) et le contrôle (écriture) sont sur
  des routes distinctes, ce qui simplifie le raisonnement et les tests.
- Pas de machinerie WebSocket à maintenir (handshake, heartbeat manuel, gestion
  d'état de socket).
- Limites assumées : une connexion SSE par client, et le flux reste
  unidirectionnel. Si un jour un besoin réellement bidirectionnel apparaît
  (édition collaborative, par exemple), il faudra rouvrir la décision.
- Le proxy/serveur doit laisser passer les réponses non bufferisées
  (`text/event-stream`) pour que les événements arrivent au fil de l'eau.

## Alternatives considérées

- WebSocket : canal bidirectionnel complet. Inutile ici puisque le client
  n'émet pas de flux continu ; il faudrait gérer à la main la reconnexion, le
  replay des événements et le heartbeat, pour un gain nul sur ce cas d'usage.
- Polling HTTP : le front interrogerait périodiquement `GET /api/train/state`.
  Simple mais mauvais compromis : latence visible entre deux sondages, et
  charge serveur proportionnelle au nombre de clients et à la fréquence, alors
  que SSE pousse l'information dès qu'elle existe.
