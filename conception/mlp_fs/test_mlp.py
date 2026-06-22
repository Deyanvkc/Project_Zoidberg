import os, sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# import des classes
from src.dataset._legacy_image_processor import ImageProcessor
from conception.mlp_fs.mlp_tester import MLPTester

if __name__ == "__main__":
    neurones = 16
    epochs = 50

    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    # on compose le chemin via la racine
    chemin_normal = os.path.join(dossier_racine, "data", "chest_Xray", "test", "NORMAL")
    chemin_pneumonia = os.path.join(dossier_racine, "data", "chest_Xray", "test", "PNEUMONIA")

    test_data_normal = os.listdir(chemin_normal)
    test_data_pneumonia = os.listdir(chemin_pneumonia)

    X_test = [] # contient toutes les images aplaties et normalisées
    Y_test = [] # contient la réalité, le resultat vrai (les étiquettes 0 ou 1)

    Y_normal_test = [0] * len(test_data_normal)
    Y_pneumonia_test = [1] * len(test_data_pneumonia)
    length_ttl = len(test_data_normal) + len(test_data_pneumonia)

    for i in range(len(Y_normal_test)):
        Y_test.append(Y_normal_test[i])

    for i in range(len(Y_pneumonia_test)):
        Y_test.append(Y_pneumonia_test[i])

    ImageProcessor.conversion_img(chemin_normal, test_data_normal, X_test)
    ImageProcessor.conversion_img(chemin_pneumonia, test_data_pneumonia, X_test)

    tester = MLPTester(epochs=epochs, neurones=neurones)
    tester.test(X_test, Y_test)