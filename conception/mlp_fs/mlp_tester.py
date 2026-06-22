import os
import sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src._legacy.math_utils import MathUtils
from src._legacy.model_manager import ModelManager

class MLPTester:
    def __init__(self, epochs, neurones):
        self.epochs = epochs
        self.neurones = neurones
        self.modele_charge = ModelManager.chargement_mlp_model(epochs, neurones)
        self.W1 = self.modele_charge["W1"]
        self.B1 = self.modele_charge["B1"]
        self.W2 = self.modele_charge["W2"]
        self.B2 = self.modele_charge["B2"]

    def test(self, X_test, Y_test):
        bonnes_predictions = 0

        # On teste chaque image de l'ensemble de test
        for i in range(len(X_test)):
            image_a_tester = X_test[i]
            vraie_etiquette = Y_test[i]
            A1 = []

            # On fait la prédiction (result[0] = w, result[1] = b)
            for j in range(self.neurones):
                A1.append(MathUtils.predict(image_a_tester, self.W1[j], self.B1[j]))

            probabilite = MathUtils.predict(A1, self.W2, self.B2)

            # Si la probabilité est > 0.5, le modèle dit "Pneumonie" (1), sinon "Normal" (0)
            prediction_finale = 1 if probabilite > 0.5 else 0

            # On vérifie si le modèle a eu juste
            if prediction_finale == vraie_etiquette:
                bonnes_predictions += 1

        print(f"Précision du modèle : {bonnes_predictions / len(X_test) * 100}%")
