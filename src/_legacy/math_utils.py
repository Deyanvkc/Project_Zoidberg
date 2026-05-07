import math

class MathUtils:
    # fonction de division des pixels
    @staticmethod
    def divisionPixel(pixels):
        for i in range(len(pixels)):
            pixels[i] = pixels[i] / 255
        return pixels

    # Fonction d'activation sigmoid qui permet de définir une probabilité comprise entre 1 et 0
    @staticmethod
    def sigmoid(z):
        sigmoid = 1 / (1 + math.exp(-z))
        return sigmoid

    # Fonction de prédicition qui prend pour x une liste de valeur, pour w une liste de poids (les deux ont la mm length) et pour b un biais
    # La somme de la liste x par w est le produit scalaire auquel on ajout le biais
    @staticmethod
    def predict(x, w, b):
        sum = 0
        for i in range(len(x)):
                sum += x[i] * w[i]
        return MathUtils.sigmoid(sum + b)

    # Fonction de perte logistique qui prend y_true (valeur réelle) et y_pred (valeur de la fonction predict)
    # Elle pénalise le modèle s'il prédit 1 quand la valeur reelle est 0 et inversement
    @staticmethod
    def compute_loss(y_true, y_pred):
        y_pred = min(0.9999, y_pred)
        y_pred = max(0.0001, y_pred)
        loss = - (y_true * math.log(y_pred) + (1 - y_true) * math.log(1 - y_pred))
        return loss

    # Descente de gradient, entrainer  le modèle en ajustants poids et biais
    @staticmethod
    def update_parameters(w, b, x, y_true, y_pred, learning_rate):
        erreur = y_pred - y_true
        db = erreur  # ajustement pour le biais est égal à l'erreur
        b = b - learning_rate * db
        for i in range(len(w)):
            w[i] = w[i] - learning_rate * (erreur * x[i])
        return w, b
