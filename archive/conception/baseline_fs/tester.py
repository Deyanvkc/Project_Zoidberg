import os, sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.dataset.loader import PneumoniaDataset
from src.models.baseline import BaselineModel

class BaselineTester:
    def __init__(self, data_dir, epochs=120):
        self.data_dir = data_dir
        self.epochs = epochs
        self.model = BaselineModel()
        self.X_test = []
        self.Y_test = []

    def load_data(self):
        # Utilisation du nouveau dataset unifié
        ds = PneumoniaDataset(
            root=self.data_dir,
            image_size=64,
            output_format="flat",
            n_classes=2,
            balance_strategy=None
        )
        self.X_test, self.Y_test = ds.load()

    def run(self):
        print("Chargement du modèle...")
        self.model.load_model(self.epochs)

        print("Chargement des données de test...")
        self.load_data()

        print("Évaluation du modèle Baseline...")
        report = self.model.evaluate(self.X_test, self.Y_test)
        print(f"\nPrécision globale : {report['accuracy'] * 100:.2f}%")
        return report['accuracy'] * 100

if __name__ == "__main__":
    dossier_script = os.path.dirname(__file__)
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))
    data_directory = os.path.join(dossier_racine, "dataset", "chest_xray", "test")

    tester = BaselineTester(data_dir=data_directory, epochs=120)
    tester.run()