import os, sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.dataset.loader import PneumoniaDataset
from src.models.baseline import BaselineModel

class BaselineTrainer:
    def __init__(self, data_dir, epochs=120, learning_rate=0.003):
        self.data_dir = data_dir
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.model = BaselineModel()
        self.X_train = []
        self.Y_train = []

    def load_data(self):
        # Utilisation du nouveau dataset unifié
        ds = PneumoniaDataset(
            root=self.data_dir,
            image_size=64,
            output_format="flat",
            n_classes=2,
            augmentations=[
                ("rotation", {"max_angle": 10, "p": 0.5}),
                ("zoom", {"scale_min": 0.9, "scale_max": 1.1, "p": 0.5}),
                ("brightness", {"factor_range": [0.8, 1.2], "p": 0.4}),
                ("contrast", {"factor_range": [0.8, 1.2], "p": 0.4})
            ],
            balance_strategy="oversample"
        )
        self.X_train, self.Y_train = ds.load()

    def run(self):
        print("Chargement des données d'entrainement...")
        self.load_data()
        print("Entrainement démarré...")
        self.model.train(self.X_train, self.Y_train, self.epochs, self.learning_rate)
        self.model.save_model(self.epochs)
        print("Modèle sauvegardé avec succès.")

if __name__ == "__main__":
    dossier_script = os.path.dirname(__file__)
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))
    data_directory = os.path.join(dossier_racine, "dataset", "chest_xray", "train")
    
    trainer = BaselineTrainer(data_dir=data_directory, epochs=120, learning_rate=0.003)
    trainer.run()