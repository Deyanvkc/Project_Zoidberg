import math, os, random, json, sys

# chemin absolu du dossier parent - on l'ajoute à sys.path
dossier_parent = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(dossier_parent)

# import des fonctions
from utils.functions import *
from PIL import Image # package PILLOW pour le traitement d'image

# boucle d'entrainement
def train(X, Y, epochs, learning_rate):
    b = 0
    w = [0] * len(X[0])

    for epoch in range(epochs):
        index = []

        for i in range(len(X)):
            index.append(i)

        random.shuffle(index)

        X_train_shuffle = []
        Y_train_shuffle = []

        for i in range(len(index)):
            X_train_shuffle.append(X[index[i]])

        for i in range(len(index)):
            Y_train_shuffle.append(Y[index[i]])

        for i in range(len(X)):
            x_i = X_train_shuffle[i]  # Les caractéristiques de l'observation actuelle
            y_true = Y_train_shuffle[i]  # La vraie étiquette correspondante (0 ou 1)

            # Étape 1 : Faire la prédiction
            y_pred = predict(x_i, w, b)

            # Calcul de la perte
            loss = compute_loss(y_true, y_pred)

            # Étape 2 : Mettre à jour les paramètres
            w, b = update_parameters(w, b, x_i, y_true, y_pred, learning_rate)

        # Print
        print(f"Époque {epoch + 1}/{epochs} terminée. Perte sur la dernière image : {loss:.4f}")

    return w, b

# récupération des données d'entrainement
train_data_normal = os.listdir("../../data/chest_Xray/train/NORMAL/")
train_data_pneumonia = os.listdir("../../data/chest_Xray/train/PNEUMONIA/")

# on définit X contenant les images aplaties et Y contenant les étiquettes correspondantes (0 pour normal, 1 pour pneumonia)
X_train = [] # contient toutes tes images aplaties et normalisées
Y_train = [] # contient la vérité terrain (les étiquettes 0 ou 1)

conversion_img("../../data/chest_Xray/train/NORMAL/", train_data_normal, X_train)
conversion_img("../../data/chest_Xray/train/PNEUMONIA/", train_data_pneumonia, X_train)

epochs = 120
learning_rate = 0.003

# on ajoute un chiffre binaire a chaque type d'image pour la liste finale Y
Y_normal = [0] * len(train_data_normal)
Y_pneumonia = [1] * len(train_data_pneumonia)
length_ttl = len(train_data_normal) + len(train_data_pneumonia)

for i in range(len(Y_normal)):
    Y_train.append(Y_normal[i])

for i in range(len(Y_pneumonia)):
    Y_train.append(Y_pneumonia[i])

result = train(X_train, Y_train, epochs, learning_rate)
parametres_modele = { "W": result[0], "B": result[1] }
sauvegarde_baseline_model(parametres_modele, epochs)
