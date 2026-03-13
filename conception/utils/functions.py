import math, os, random, json
from PIL import Image # package PILLOW pour le traitement d'image

# fonction de division des pixels
def divisionPixel(pixels):
    for i in range(len(pixels)):
        pixels[i] = pixels[i] / 255
    return pixels

# Fonction d'activation sigmoid qui permet de définir une probabilité comprise entre 1 et 0
def sigmoid(z):
    sigmoid = 1 / (1 + math.exp(-z))
    return sigmoid

# Fonction de prédicition qui prend pour x une liste de valeur, pour w une liste de poids (les deux ont la mm length) et pour b un biais
# La somme de la liste x par w est le produit scalaire auquel on ajout le biais
def predict(x, w, b):
    sum = 0
    for i in range(len(x)):
            sum += x[i] * w[i]
    return sigmoid(sum + b)

# Fonction de perte logistique qui prend y_true (valeur réelle) et y_pred (valeur de la fonction predict)
# Elle pénalise le modèle s'il prédit 1 quand la valeur reelle est 0 et inversement
def compute_loss(y_true, y_pred):
    y_pred = min(0.9999, y_pred)
    y_pred = max(0.0001, y_pred)
    loss = - (y_true * math.log(y_pred) + (1 - y_true) * math.log(1 - y_pred))
    return loss

# Descente de gradient, entrainer  le modèle en ajustants poids et biais
def update_parameters(w, b, x, y_true, y_pred, learning_rate):
    erreur = y_pred - y_true
    db = erreur  # ajustement pour le biais est égal à l'erreur
    b = b - learning_rate * db
    for i in range(len(w)):
        w[i] = w[i] - learning_rate * (erreur * x[i])
    return w, b

# on aplatit les images (avec option d'augmentation)
def conversion_img(path, data_list, target, augment=False):
    for image in data_list:
        if image.startswith('.'):
            continue
        complete_path = os.path.join(path, image)

        # Image originale
        img = Image.open(complete_path).convert('L').resize((64, 64))
        pixels = list(img.get_flattened_data())
        pixels = divisionPixel(pixels)
        target.append(pixels)

        # Si augment est true, on ajoute le miroir
        if augment:
            img_reverse = img.transpose(Image.FLIP_LEFT_RIGHT)
            pixels_reverse = list(img_reverse.get_flattened_data())
            pixels_reverse = divisionPixel(pixels_reverse)
            target.append(pixels_reverse)

# --------- Baseline -------------
def sauvegarde_baseline_model(parametres_modele, epochs):
    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    # on compose le chemin via la racine
    chemin = os.path.join(dossier_racine, "models", "baseline", f"model_baseline_{epochs}.json")

    with open(chemin, "w") as fichier:
        json.dump(parametres_modele, fichier)

def chargement_baseline_model(epochs):
    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    # on compose le chemin via la racine
    chemin = os.path.join(dossier_racine, "models", "baseline", f"model_baseline_{epochs}.json")

    with open(chemin, "r") as fichier:
        modele_charge = json.load(fichier)
        return modele_charge

# --------- MLP -------------
def sauvegarde_mlp_model(parametres_modele, epochs, neurones):
    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    # on compose le chemin via la racine
    chemin = os.path.join(dossier_racine, "models", "mlp", f"model_mlp_{epochs}_{neurones}.json")

    with open(chemin, "w") as fichier:
        json.dump(parametres_modele, fichier)

def chargement_mlp_model(epochs, neurones):
    # dossier actuel
    dossier_script = os.path.dirname(__file__)

    # on remonte de 2 cran pour la racine
    dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

    # on compose le chemin via la racine
    chemin = os.path.join(dossier_racine, "models", "mlp", f"model_mlp_{epochs}_{neurones}.json")

    with open(chemin, "r") as fichier:
        modele_charge = json.load(fichier)
        return modele_charge