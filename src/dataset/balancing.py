"""Stratégies de gestion du déséquilibre des classes.

À implémenter dans EPIC 2. Le dataset chest_Xray a ~75 % PNEUMONIA dans
le train set, ce qui rend l'accuracy seule trompeuse.

Stratégies à fournir :
- ``oversample_minority(X, y)``  → duplique les NORMAL
- ``undersample_majority(X, y)`` → enlève des PNEUMONIA
- ``compute_class_weights(y)``   → poids à passer à la BCE pondérée
"""

raise NotImplementedError("balancing — à implémenter dans EPIC 2")
