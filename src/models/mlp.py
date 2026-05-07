import os
import random
import sys

# On ajoute la racine du dépôt à sys.path pour que les helpers legacy restent importables.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src._legacy.math_utils import MathUtils

class MLP:
    def __init__(self, neurones, epochs, learning_rate):
        self.neurones = neurones
        self.epochs = epochs
        self.learning_rate = learning_rate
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

                for j in range(self.neurones):
                    A1.append(MathUtils.predict(x_i, self.W1[j], self.B1[j]))

                # Étape 1 : Faire la prédiction
                y_pred = MathUtils.predict(A1, self.W2, self.B2)

                # Calcul de la perte
                loss = MathUtils.compute_loss(y_true, y_pred)

                # Étape 2 : Mettre à jour les paramètres
                dz2 = y_pred - y_true
                self.B2 = self.B2 - self.learning_rate * dz2

                for j in range(self.neurones):
                    dz1_j = self.W2[j] * dz2 * A1[j] * (1 - A1[j])
                    self.B1[j] = self.B1[j] - self.learning_rate * dz1_j

                    for k in range(len(x_i)):
                        self.W1[j][k] = self.W1[j][k] - self.learning_rate * (dz1_j * x_i[k])

                for j in range(self.neurones):
                    self.W2[j] = self.W2[j] - self.learning_rate * (dz2 * A1[j])

            # Print
            print(f"Époque {epoch + 1}/{self.epochs} terminée. Perte sur la dernière image : {loss:.4f}")

        return {"W1": self.W1, "B1": self.B1, "W2": self.W2, "B2": self.B2}
