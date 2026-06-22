import os, json

class ModelManager:
    # --------- Baseline -------------
    @staticmethod
    def sauvegarde_baseline_model(parametres_modele, epochs):
        # dossier actuel
        dossier_script = os.path.dirname(__file__)

        # on remonte de 2 cran pour la racine
        dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

        # on compose le chemin via la racine
        chemin = os.path.join(dossier_racine, "models", "baseline", f"model_baseline_{epochs}.json")

        with open(chemin, "w") as fichier:
            json.dump(parametres_modele, fichier)

    @staticmethod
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
    @staticmethod
    def sauvegarde_mlp_model(parametres_modele, epochs, neurones):
        # dossier actuel
        dossier_script = os.path.dirname(__file__)

        # on remonte de 2 cran pour la racine
        dossier_racine = os.path.abspath(os.path.join(dossier_script, '..', '..'))

        # on compose le chemin via la racine
        chemin = os.path.join(dossier_racine, "models", "mlp", f"model_mlp_{epochs}_{neurones}.json")

        with open(chemin, "w") as fichier:
            json.dump(parametres_modele, fichier)

    @staticmethod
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
