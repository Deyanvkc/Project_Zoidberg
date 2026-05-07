import math
import os
import random
import json

class BaselineModel:
    def __init__(self):
        self.w = None
        self.b = 0

    def _sigmoid(self, z):
        return 1 / (1 + math.exp(-z))

    def predict(self, x):
        sum_val = 0
        for i in range(len(x)):
            sum_val += x[i] * self.w[i]
        return self._sigmoid(sum_val + self.b)

    def _compute_loss(self, y_true, y_pred):
        y_pred = min(0.9999, y_pred)
        y_pred = max(0.0001, y_pred)
        return - (y_true * math.log(y_pred) + (1 - y_true) * math.log(1 - y_pred))

    def _update_parameters(self, x, y_true, y_pred, learning_rate):
        erreur = y_pred - y_true
        self.b -= learning_rate * erreur
        for i in range(len(self.w)):
            self.w[i] -= learning_rate * (erreur * x[i])

    def train(self, X, Y, epochs, learning_rate):
        self.b = 0
        self.w = [0] * len(X[0])

        for epoch in range(epochs):
            index = list(range(len(X)))
            random.shuffle(index)

            # Shuffle arrays
            X_train_shuffle = [X[i] for i in index]
            Y_train_shuffle = [Y[i] for i in index]

            loss = 0
            for i in range(len(X)):
                x_i = X_train_shuffle[i]
                y_true = Y_train_shuffle[i]

                # Prediction step
                y_pred = self.predict(x_i)

                # Loss computation
                loss = self._compute_loss(y_true, y_pred)

                # Update weights and bias
                self._update_parameters(x_i, y_true, y_pred, learning_rate)

            print(f"Époque {epoch + 1}/{epochs} terminée. Perte sur la dernière image : {loss:.4f}")

    def save_model(self, epochs):
        parametres_modele = { "W": self.w, "B": self.b }
        dossier_script = os.path.dirname(__file__)
        dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))
        chemin = os.path.join(dossier_racine, "models", "baseline", f"model_baseline_{epochs}.json")

        # Create directories if they don't exist
        os.makedirs(os.path.dirname(chemin), exist_ok=True)

        with open(chemin, "w") as fichier:
            json.dump(parametres_modele, fichier)

    def load_model(self, epochs):
        dossier_script = os.path.dirname(__file__)
        dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))
        chemin = os.path.join(dossier_racine, "models", "baseline", f"model_baseline_{epochs}.json")

        with open(chemin, "r") as fichier:
            modele_charge = json.load(fichier)
            self.w = modele_charge["W"]
            self.b = modele_charge["B"]

    def evaluate(self, X, y, class_names=None):
        """Evalue le modele sur (X, y) et retourne un classification_report complet.

        Pratique pour les notebooks et le dashboard : sortie identique pour les
        3 algorithmes du projet, ce qui permet un evaluateur generique.

        Args:
            X: liste des features (vecteurs 1D normalises).
            y: labels (entiers 0 = NORMAL ou 1 = PNEUMONIA).
            class_names: noms a afficher dans le rapport.

        Returns:
            Dict produit par ``src.metrics.classification_report``, incluant
            accuracy, confusion_matrix, per_class precision/recall/F1,
            ROC-AUC et average_precision.
        """
        # Import local pour eviter une dependance circulaire potentielle
        from src.metrics import classification_report

        if class_names is None:
            class_names = ["NORMAL", "PNEUMONIA"]

        y_proba = [self.predict(x) for x in X]
        y_pred = [1 if p >= 0.5 else 0 for p in y_proba]
        return classification_report(
            y, y_pred, y_proba=y_proba, n_classes=2, class_names=class_names,
        )