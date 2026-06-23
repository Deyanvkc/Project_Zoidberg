import os, sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# import des classes
from conception.mlp_fs.mlp_tester import MLPTester

if __name__ == "__main__":
    neurones = 16
    epochs = 50

    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    from src.dataset.loader import PneumoniaDataset

    # on définit X_test et Y_test via PneumoniaDataset
    ds = PneumoniaDataset(
        root=os.path.join(dossier_racine, "data", "chest_Xray", "test"),
        image_size=64,
        output_format="flat",
        n_classes=2,
        balance_strategy=None
    )
    X_test, Y_test = ds.load()

    tester = MLPTester(epochs=epochs, neurones=neurones)
    tester.test(X_test, Y_test)