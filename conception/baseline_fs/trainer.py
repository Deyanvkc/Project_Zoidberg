import os, sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.dataset._legacy_data_loader import DataLoader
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
        path_normal = os.path.join(self.data_dir, "NORMAL")
        path_pneumonia = os.path.join(self.data_dir, "PNEUMONIA")

        train_data_normal = os.listdir(path_normal)
        train_data_pneumonia = os.listdir(path_pneumonia)

        DataLoader.conversion_img(path_normal, train_data_normal, self.X_train)
        DataLoader.conversion_img(path_pneumonia, train_data_pneumonia, self.X_train)

        # Labels
        self.Y_train.extend([0] * len(train_data_normal))
        self.Y_train.extend([1] * len(train_data_pneumonia))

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
    data_directory = os.path.join(dossier_racine, "data", "chest_Xray", "train")
    
    trainer = BaselineTrainer(data_dir=data_directory, epochs=30, learning_rate=0.005)
    trainer.run()