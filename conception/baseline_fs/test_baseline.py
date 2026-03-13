import math, os, random, json, sys

# chemin absolu du dossier parent - on l'ajoute à sys.path
dossier_parent = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(dossier_parent)

# import des fonctions
from utils.functions import *

epochs = 100    # Choix du modèle par époque

modele_charge = chargement_baseline_model(epochs)     # Masquer si sauvegarde modele
W, B = modele_charge["W"], modele_charge["B"]         # Masquer si sauvegarde modele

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
Y_test = [] # contient la vérité terrain (les étiquettes 0 ou 1)

Y_normal_test = [0] * len(test_data_normal)
Y_pneumonia_test = [1] * len(test_data_pneumonia)
length_ttl = len(test_data_normal) + len(test_data_pneumonia)

for i in range(len(Y_normal_test)):
    Y_test.append(Y_normal_test[i])

for i in range(len(Y_pneumonia_test)):
    Y_test.append(Y_pneumonia_test[i])

conversion_img(chemin_normal, test_data_normal, X_test)
conversion_img(chemin_pneumonia, test_data_pneumonia, X_test)

bonnes_predictions = 0

# On teste chaque image de l'ensemble de test
for i in range(len(X_test)):
    image_a_tester = X_test[i]
    vraie_etiquette = Y_test[i]

    # On fait la prédiction (result[0] = w, result[1] = b)
    probabilite = predict(image_a_tester, W, B) # Masquer si chargement modele
    # probabilite = predict(image_a_tester, W, B)  # Masquer si sauvegarde modele

    # Si la probabilité est > 0.5, le modèle dit "Pneumonie" (1), sinon "Normal" (0)
    prediction_finale = 1 if probabilite > 0.5 else 0

    # On vérifie si le modèle a eu juste
    if prediction_finale == vraie_etiquette:
        bonnes_predictions += 1

print(f"Précision du modèle : {bonnes_predictions / len(X_test) * 100}%")