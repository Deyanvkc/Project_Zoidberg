import os, sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.mlp import MLP
from archive.conception.model_manager import ModelManager

if __name__ == "__main__":
    neurones = 16
    epochs = 45

    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    from src.dataset.loader import PneumoniaDataset

    # on définit X_test et Y_test via PneumoniaDataset
    ds = PneumoniaDataset(
        root=os.path.join(dossier_racine, "dataset", "chest_xray", "test"),
        image_size=64,
        output_format="flat",
        n_classes=2,
        balance_strategy=None
    )
    X_test, Y_test = ds.load()

    # Chargement du modèle via ModelManager
    modele_charge = ModelManager.chargement_mlp_model(epochs, neurones)
    
    # On instancie un objet MLP pour utiliser sa méthode evaluate
    mlp = MLP(neurones=neurones, epochs=epochs, learning_rate=0)
    mlp.W1 = modele_charge["W1"]
    mlp.B1 = modele_charge["B1"]
    mlp.W2 = modele_charge["W2"]
    mlp.B2 = modele_charge["B2"]

    # Évaluation (calcule précision, rappel, f1-score au lieu d'une simple précision)
    print("Évaluation du modèle MLP...")
    report = mlp.evaluate(X_test, Y_test)
    print(f"\nPrécision globale : {report['accuracy'] * 100:.2f}%")