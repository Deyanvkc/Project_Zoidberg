import math, os, random, json, sys

# chemin absolu du dossier parent - on l'ajoute à sys.path
dossier_parent = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(dossier_parent)

# import des fonctions
from utils.functions import *

# boucle d'entrainement
def train(X, Y, epochs, learning_rate, neurones):

    W1 = [] # liste de 16 listes de poids pour les 16 neurones de la couche cachée
    W2 = [] # liste de poids pour les 16 neurones de la couche cachée vers la sortie
    B1 = [0] * neurones # liste de biais pour les 16 neurones de la couche cachée
    B2 = 0  # biais pour la sortie

    for i in range(neurones):
        W2.append(random.uniform(-0.1, 0.1))

    for i in range(neurones):
        W1_i = []
        for j in range(len(X[0])):
            W1_i.append(random.uniform(-0.1, 0.1))
        W1.append(W1_i)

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
            A1 = []

            for j in range(neurones):
                A1.append(predict(x_i, W1[j], B1[j]))

            # Étape 1 : Faire la prédiction
            y_pred = predict(A1, W2, B2)

            # Calcul de la perte
            loss = compute_loss(y_true, y_pred)

            # Étape 2 : Mettre à jour les paramètres
            dz2 = y_pred - y_true
            B2 = B2 - learning_rate * dz2

            for j in range(neurones):
                dz1_j = W2[j] * dz2 * A1[j] * (1 - A1[j])
                B1[j] = B1[j] - learning_rate * dz1_j

                for k in range(len(x_i)):
                    W1[j][k] = W1[j][k] - learning_rate * (dz1_j * x_i[k])

            for j in range(neurones):
                W2[j] = W2[j] - learning_rate * (dz2 * A1[j])

        # Print
        print(f"Époque {epoch + 1}/{epochs} terminée. Perte sur la dernière image : {loss:.4f}")

    return W1, B1, W2, B2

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
X_train = [] # contient toutes tes images aplaties et normalisées
Y_train = [] # contient la vérité terrain (les étiquettes 0 ou 1)

conversion_img(chemin_normal, train_data_normal, X_train, True)
conversion_img(chemin_pneumonia, train_data_pneumonia, X_train, True)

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

result = train(X_train, Y_train, epochs, learning_rate, neurones)
parametres_modele = { "W1": result[0], "B1": result[1], "W2": result[2], "B2": result[3] }

sauvegarde_mlp_model(parametres_modele, epochs, neurones)