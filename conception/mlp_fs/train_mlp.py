import os, sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# import des classes
from src._legacy.model_manager import ModelManager
from src.models.mlp import MLP

if __name__ == "__main__":
    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    from src.dataset.loader import PneumoniaDataset

    # on définit X_train et Y_train via PneumoniaDataset
    ds = PneumoniaDataset(
        root=os.path.join(dossier_racine, "dataset", "chest_xray", "train"),
        image_size=64,
        output_format="flat",
        n_classes=2,
        balance_strategy=None
    )
    X_train, Y_train = ds.load()

    neurones = 18
    epochs = 1
    learning_rate = 0.005

    mlp = MLP(neurones=neurones, epochs=epochs, learning_rate=learning_rate)
    parametres_modele = mlp.train(X_train, Y_train)

    ModelManager.sauvegarde_mlp_model(parametres_modele, epochs, neurones)