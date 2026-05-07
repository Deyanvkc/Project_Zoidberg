import os, sys

# Racine du dépôt sur sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# import des classes
from src.dataset._legacy_image_processor import ImageProcessor
from src._legacy.model_manager import ModelManager
from src.models.mlp import MLP

if __name__ == "__main__":
    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    # on compose le chemin via la racine
    chemin_normal = os.path.join(dossier_racine, "data", "chest_Xray", "train", "NORMAL")
    chemin_pneumonia = os.path.join(dossier_racine, "data", "chest_Xray", "train", "PNEUMONIA")

    # récupération des données d'entrainement
    train_data_normal = os.listdir(chemin_normal)
    train_data_pneumonia = os.listdir(chemin_pneumonia)

    # on définit X contenant les images aplaties et Y contenant les étiquettes correspondantes (0 pour normal, 1 pour pneumonia)
    X_train = [] # contient toutes les images aplaties et normalisées
    Y_train = [] # contient la vérité terrain (les étiquettes 0 ou 1)

    ImageProcessor.conversion_img(chemin_normal, train_data_normal, X_train, True)
    ImageProcessor.conversion_img(chemin_pneumonia, train_data_pneumonia, X_train, True)

    neurones = 16
    epochs = 55
    learning_rate = 0.005

    # on ajoute un chiffre binaire a chaque type d'image pour la liste finale Y
    Y_normal = [0] * len(train_data_normal)*2
    Y_pneumonia = [1] * len(train_data_pneumonia)*2
    length_ttl = len(train_data_normal) + len(train_data_pneumonia)

    for i in range(len(Y_normal)):
        Y_train.append(Y_normal[i])

    for i in range(len(Y_pneumonia)):
        Y_train.append(Y_pneumonia[i])

    mlp = MLP(neurones=neurones, epochs=epochs, learning_rate=learning_rate)
    parametres_modele = mlp.train(X_train, Y_train)

    ModelManager.sauvegarde_mlp_model(parametres_modele, epochs, neurones)