import os, sys

# chemin absolu du dossier parent - on l'ajoute à sys.path
dossier_parent = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if dossier_parent not in sys.path:
    sys.path.append(dossier_parent)

from utils.data_loader import DataLoader
from baseline_model import BaselineModel

class BaselineTester:
    def __init__(self, data_dir, epochs=120):
        self.data_dir = data_dir
        self.epochs = epochs
        self.model = BaselineModel()
        self.X_test = []
        self.Y_test = []

    def load_data(self):
        path_normal = os.path.join(self.data_dir, "NORMAL")
        path_pneumonia = os.path.join(self.data_dir, "PNEUMONIA")

        test_data_normal = os.listdir(path_normal)
        test_data_pneumonia = os.listdir(path_pneumonia)

        DataLoader.conversion_img(path_normal, test_data_normal, self.X_test)
        DataLoader.conversion_img(path_pneumonia, test_data_pneumonia, self.X_test)

        self.Y_test.extend([0] * len(test_data_normal))
        self.Y_test.extend([1] * len(test_data_pneumonia))

    def run(self):
        print("Chargement du modèle...")
        self.model.load_model(self.epochs)

        print("Chargement des données de test...")
        self.load_data()

        bonnes_predictions = 0
        for i in range(len(self.X_test)):
            probabilite = self.model.predict(self.X_test[i])
            prediction_finale = 1 if probabilite > 0.5 else 0

            if prediction_finale == self.Y_test[i]:
                bonnes_predictions += 1

        precision = bonnes_predictions / len(self.X_test) * 100
        print(f"Précision du modèle : {precision}%")
        return precision

if __name__ == "__main__":
    dossier_script = os.path.dirname(__file__)
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))
    data_directory = os.path.join(dossier_racine, "data", "chest_Xray", "test")

    tester = BaselineTester(data_dir=data_directory, epochs=120)
    tester.run()