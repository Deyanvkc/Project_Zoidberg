"""Classifieur hiérarchique a deux etages (cascade).

Strategie :

    Etage 1 : modele binaire NORMAL vs PNEUMONIA
        |
        +-- si NORMAL  -> retour direct
        |
        +-- si PNEUMONIA -> on passe a l'etage 2
                Etage 2 : modele binaire VIRUS vs BACTERIA

Chacun des deux etages est un classifieur entraine separement (typiquement
un CNN). Le wrapper ``HierarchicalClassifier`` orchestre les deux et expose
une API unifiee :

    from src.models.hierarchical import HierarchicalClassifier
    from model_io import load_model

    stage1 = load_model("checkpoints/hierarchical/stage1_normal_vs_pneumonia.json")
    stage2 = load_model("checkpoints/hierarchical/stage2_virus_vs_bacteria.json")
    clf = HierarchicalClassifier(stage1, stage2)

    pred  = clf.predict(image_tensor)        # -> {"class": "PNEUMONIA-VIRUS", ...}
    proba = clf.predict_proba(image_tensor)  # -> [P(NORMAL), P(VIRUS), P(BACTERIA)]

    clf.save("checkpoints/hierarchical/cascade_v1")
    clf2 = HierarchicalClassifier.load("checkpoints/hierarchical/cascade_v1")

Convention de label utilisee partout :

    | label texte         | index 3-classes |
    |---------------------|-----------------|
    | "NORMAL"            | 0               |
    | "PNEUMONIA-VIRUS"   | 1               |
    | "PNEUMONIA-BACTERIA"| 2               |

Les modeles sous-jacents sont attendus avec une couche de sortie a 2 neurones
+ softmax (MULTI_CLASS). Convention :

    Etage 1 : output[0] = P(NORMAL),   output[1] = P(PNEUMONIA)
    Etage 2 : output[0] = P(VIRUS),    output[1] = P(BACTERIA)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# Index de classe pour la representation 3-classes plate (softmax flat).
CLASS_INDEX = {"NORMAL": 0, "PNEUMONIA-VIRUS": 1, "PNEUMONIA-BACTERIA": 2}
INDEX_CLASS = {v: k for k, v in CLASS_INDEX.items()}


def _argmax(values):
    best_i, best_v = 0, values[0]
    for i in range(1, len(values)):
        if values[i] > best_v:
            best_v, best_i = values[i], i
    return best_i


class HierarchicalClassifier:
    """Cascade : binaire (normal/pneumonia) puis sous-type (virus/bacteria).

    Args:
        stage1_model: modele binaire NORMAL vs PNEUMONIA (output_size=2 + softmax).
        stage2_model: modele binaire VIRUS vs BACTERIA (output_size=2 + softmax),
                      entraine **uniquement sur des images de pneumonie**.
    """

    def __init__(self, stage1_model, stage2_model) -> None:
        self.stage1 = stage1_model
        self.stage2 = stage2_model

    # --- Prediction ----------------------------------------------------

    def predict(self, x) -> dict[str, Any]:
        """Predit la classe d'une image.

        Returns:
            Dict structure :
            - {"class": "NORMAL", "confidence": float, "p_pneumonia": float}
            - {"class": "PNEUMONIA-VIRUS",    "confidence_pneumonia": float,
                "confidence_subtype": float, "p_pneumonia": float}
            - {"class": "PNEUMONIA-BACTERIA", "confidence_pneumonia": float,
                "confidence_subtype": float, "p_pneumonia": float}
        """
        out1 = self.stage1.predict(x)
        p_pneumonia = float(out1[1])

        if p_pneumonia < 0.5:
            return {
                "class": "NORMAL",
                "confidence": 1.0 - p_pneumonia,
                "p_pneumonia": p_pneumonia,
            }

        out2 = self.stage2.predict(x)
        p_virus, p_bacteria = float(out2[0]), float(out2[1])
        if p_bacteria >= p_virus:
            sub_label = "BACTERIA"
            sub_conf = p_bacteria
        else:
            sub_label = "VIRUS"
            sub_conf = p_virus

        return {
            "class": f"PNEUMONIA-{sub_label}",
            "confidence_pneumonia": p_pneumonia,
            "confidence_subtype": sub_conf,
            "p_pneumonia": p_pneumonia,
        }

    def predict_proba(self, x) -> list[float]:
        """Renvoie [P(NORMAL), P(VIRUS), P(BACTERIA)] sommes a ~1.

        Decomposition probabiliste :
            P(NORMAL)   = 1 - P(pneumonia)
            P(VIRUS)    = P(pneumonia) * P(virus    | pneumonia)
            P(BACTERIA) = P(pneumonia) * P(bacteria | pneumonia)

        Le passage par l'etage 2 est inconditionnel ici (contrairement a
        ``predict()`` qui court-circuite sur < 0.5) parce qu'on veut une
        distribution de probabilite complete.
        """
        out1 = self.stage1.predict(x)
        p_pneumonia = float(out1[1])
        p_normal = float(out1[0])  # ~ 1 - p_pneumonia (egal si softmax stable)

        out2 = self.stage2.predict(x)
        p_virus_given_pneumonia = float(out2[0])
        p_bacteria_given_pneumonia = float(out2[1])

        p_virus = p_pneumonia * p_virus_given_pneumonia
        p_bacteria = p_pneumonia * p_bacteria_given_pneumonia

        return [p_normal, p_virus, p_bacteria]

    def predict_class_index(self, x) -> int:
        """Index 0 (NORMAL) / 1 (VIRUS) / 2 (BACTERIA) — pratique pour les metriques."""
        return _argmax(self.predict_proba(x))

    def evaluate(self, X, y, class_names: list[str] | None = None) -> dict:
        """Evalue la cascade sur (X, y) et retourne un classification_report complet.

        Sortie 3 classes : NORMAL / PNEUMONIA-VIRUS / PNEUMONIA-BACTERIA.

        Args:
            X: liste de tenseurs (1, H, W) attendue par les CNN sous-jacents.
            y: labels entiers 0/1/2 selon la convention CLASS_INDEX.
            class_names: noms a afficher (defaut : noms de CLASS_INDEX).

        Returns:
            Dict produit par ``src.metrics.classification_report``. Le champ
            ``roc_auc`` est ``None`` (multi-classes — pas defini sans une OvR
            explicite, qui n'est pas implementee ici).
        """
        from src.metrics import classification_report

        if class_names is None:
            class_names = [INDEX_CLASS[i] for i in range(3)]

        y_pred = [self.predict_class_index(x) for x in X]
        return classification_report(
            y, y_pred, n_classes=3, class_names=class_names,
        )

    # --- Serialisation -------------------------------------------------

    SCHEMA_VERSION = 1
    STAGE1_FILENAME = "stage1_normal_vs_pneumonia.json"
    STAGE2_FILENAME = "stage2_virus_vs_bacteria.json"
    META_FILENAME = "cascade_meta.json"

    def save(self, directory: str | Path) -> Path:
        """Sauve les deux etages dans un dossier.

        Args:
            directory: chemin du dossier (sera cree si necessaire).

        Returns:
            Le Path du dossier ecrit.
        """
        # Import local pour eviter de charger la persistance CNN si inutilisee.
        # qui peut elle-meme importer src.models.* indirectement.
        from model_io import save_model

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        save_model(self.stage1, str(directory / self.STAGE1_FILENAME))
        save_model(self.stage2, str(directory / self.STAGE2_FILENAME))

        meta = {
            "schema_version": self.SCHEMA_VERSION,
            "type": "HierarchicalClassifier",
            "stages": {
                "stage1": self.STAGE1_FILENAME,
                "stage2": self.STAGE2_FILENAME,
            },
            "class_index": CLASS_INDEX,
        }
        meta_path = directory / self.META_FILENAME
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return directory

    @classmethod
    def load(cls, directory: str | Path, backend: str | None = None) -> "HierarchicalClassifier":
        """Charge la cascade depuis un dossier produit par ``save``.

        Args:
            directory: dossier ecrit par ``save``.
            backend: "python" ou "numba" — sinon detecte depuis le checkpoint.

        Raises:
            FileNotFoundError si un des fichiers manque.
            ValueError si la meta est incompatible.
        """
        from model_io import load_model

        directory = Path(directory)
        meta_path = directory / cls.META_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(f"meta cascade introuvable : {meta_path}")

        with meta_path.open(encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("type") != "HierarchicalClassifier":
            raise ValueError(f"type de meta inattendu : {meta.get('type')}")

        stage1_path = directory / meta["stages"]["stage1"]
        stage2_path = directory / meta["stages"]["stage2"]
        stage1 = load_model(str(stage1_path), backend=backend)
        stage2 = load_model(str(stage2_path), backend=backend)
        return cls(stage1, stage2)
