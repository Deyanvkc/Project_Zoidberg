import os
import random
import sys

# On ajoute la racine du dépôt à sys.path pour que les helpers legacy restent importables.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src._legacy.math_utils import MathUtils


def _sigmoid(z: float) -> float:
    import math
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


class MLP:
    """MLP a une couche cachee. Activation cachee parametrable (sigmoid par defaut, relu en option).

    Args:
        neurones: nombre de neurones de la couche cachee.
        epochs: nombre d'epoques d'entrainement.
        learning_rate: taux d'apprentissage SGD.
        hidden_activation: "sigmoid" (defaut) ou "relu". Avec ReLU, divise
            le lr par ~5 par rapport a sigmoid pour eviter la divergence —
            les gradients passent a leur valeur brute au lieu d'etre attenues.
    """

    def __init__(self, neurones, epochs, learning_rate, hidden_activation: str = "sigmoid"):
        self.neurones = neurones
        self.epochs = epochs
        self.learning_rate = learning_rate
        if hidden_activation not in ("sigmoid", "relu"):
            raise ValueError(f"hidden_activation invalide : {hidden_activation}")
        self.hidden_activation = hidden_activation
        self.W1 = []
        self.W2 = []
        self.B1 = [0] * neurones
        self.B2 = 0

    # boucle d'entrainement
    def train(self, X, Y):

        for i in range(self.neurones):
            self.W2.append(random.uniform(-0.1, 0.1))

        for i in range(self.neurones):
            W1_i = []
            for j in range(len(X[0])):
                W1_i.append(random.uniform(-0.1, 0.1))
            self.W1.append(W1_i)

        for epoch in range(self.epochs):

            index = []

            for i in range(len(X)):
                index.append(i)

            random.shuffle(index)

            X_train_shuffle = []
            Y_train_shuffle = []

            for i in range(len(index)):
                X_train_shuffle.append(X[index[i]])

            for i in range(len(index)):
                Y_train_shuffle.append(Y[index[i]])

            for i in range(len(X)):
                x_i = X_train_shuffle[i]  # Les caractéristiques de l'observation actuelle
                y_true = Y_train_shuffle[i]  # La vraie étiquette correspondante (0 ou 1)
                A1 = []
                Z1 = []  # Pre-activations cachees, necessaires pour la derivee ReLU

                for j in range(self.neurones):
                    z = sum(x_i[k] * self.W1[j][k] for k in range(len(x_i))) + self.B1[j]
                    Z1.append(z)
                    if self.hidden_activation == "relu":
                        A1.append(z if z > 0 else 0.0)
                    else:
                        A1.append(_sigmoid(z))

                # Étape 1 : Faire la prédiction (sortie sigmoid binaire)
                y_pred = MathUtils.predict(A1, self.W2, self.B2)

                # Calcul de la perte
                loss = MathUtils.compute_loss(y_true, y_pred)

                # Étape 2 : Mettre à jour les paramètres
                dz2 = y_pred - y_true
                self.B2 = self.B2 - self.learning_rate * dz2

                for j in range(self.neurones):
                    # Derivee de l'activation cachee
                    if self.hidden_activation == "relu":
                        dact = 1.0 if Z1[j] > 0 else 0.0
                    else:
                        dact = A1[j] * (1 - A1[j])
                    dz1_j = self.W2[j] * dz2 * dact
                    self.B1[j] = self.B1[j] - self.learning_rate * dz1_j

                    for k in range(len(x_i)):
                        self.W1[j][k] = self.W1[j][k] - self.learning_rate * (dz1_j * x_i[k])

                for j in range(self.neurones):
                    self.W2[j] = self.W2[j] - self.learning_rate * (dz2 * A1[j])

            # Print
            print(f"Époque {epoch + 1}/{self.epochs} terminée. Perte sur la dernière image : {loss:.4f}")

        return {"W1": self.W1, "B1": self.B1, "W2": self.W2, "B2": self.B2}

    def predict_proba(self, x):
        """Renvoie P(PNEUMONIA) pour une image (forward pass complete)."""
        A1 = []
        for j in range(self.neurones):
            z = sum(x[k] * self.W1[j][k] for k in range(len(x))) + self.B1[j]
            if self.hidden_activation == "relu":
                A1.append(z if z > 0 else 0.0)
            else:
                A1.append(_sigmoid(z))
        return MathUtils.predict(A1, self.W2, self.B2)

    def evaluate(self, X, y, class_names=None):
        """Evalue le modele sur (X, y) et retourne un classification_report complet.

        Memes signatures et conventions que ``BaselineModel.evaluate`` pour
        permettre un evaluateur generique partage entre les 3 algorithmes.
        """
        from src.metrics import classification_report

        if class_names is None:
            class_names = ["NORMAL", "PNEUMONIA"]

        y_proba = [self.predict_proba(x) for x in X]
        y_pred = [1 if p >= 0.5 else 0 for p in y_proba]
        return classification_report(
            y, y_pred, y_proba=y_proba, n_classes=2, class_names=class_names,
        )
