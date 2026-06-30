"""Loader unifié pour le dataset Chest X-Ray Pneumonia.

Une seule classe ``PneumoniaDataset`` consommée par les 3 algorithmes
(régression logistique, MLP, CNN) selon le format de sortie demandé.

API :

    from src.dataset.loader import PneumoniaDataset

    # Pour LR/MLP — vecteur 1D normalisé dans [0, 1]
    ds_flat = PneumoniaDataset(
        root="data/chest_xray/train",
        image_size=64,
        output_format="flat",          # → vecteur (4096,)
        n_classes=2,                   # NORMAL / PNEUMONIA
        augmentations=[],
        balance_strategy=None,         # ou "oversample", "undersample"
    )

    # Pour CNN — tenseur 3D
    ds_3d = PneumoniaDataset(
        root="data/chest_xray/train",
        image_size=64,
        output_format="tensor3d",      # → (1, 64, 64)
        n_classes=2,
        augmentations=["rotation", "contrast"],
        balance_strategy="oversample",
    )

    # Étage 2 d'un classifieur hiérarchique (VIRUS vs BACTERIA)
    ds_subtype = PneumoniaDataset(
        root="data/chest_xray/train",
        image_size=64,
        output_format="tensor3d",
        n_classes=2,                   # VIRUS vs BACTERIA
        subset="pneumonia_only",
        label_mode="subtype",
    )

    X, y = ds_3d.load()                # pré-charge en RAM
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

from PIL import Image, ImageOps, ImageStat

from src.dataset.augmentation import AugmentationPipeline
from src.dataset.balancing import oversample_minority, undersample_majority


OutputFormat = Literal["flat", "tensor3d"]
LabelMode = Literal["binary", "normal_virus", "normal_bacteria", "subtype", "trinary"]
SubsetMode = Literal["all", "pneumonia_only"]
BalanceStrategy = Literal["oversample", "undersample", "class_weight"] | None
ProgressCallback = Callable[[int, int, Path, int], None]


class PneumoniaDataset:
    """Loader configurable pour les radiographies thoraciques.

    Args:
        root: chemin vers un split (ex. ``data/chest_xray/train``). Doit
            contenir des sous-dossiers ``NORMAL/`` et ``PNEUMONIA/``.
        image_size: taille cible (carrée, ex. 64).
        output_format:
            - ``"flat"``   : liste de floats de longueur image_size² ∈ [0, 1]
            - ``"tensor3d"`` : liste de listes de listes (1, image_size, image_size)
        n_classes: 2 (binaire) ou 3 (NORMAL / VIRUS / BACTERIA).
        augmentations: liste de noms d'augmentations à appliquer (vide = aucune)
            OU liste de tuples ``(nom, params)`` pour passer des paramètres.
        balance_strategy: ``None``, ``"oversample"``, ``"undersample"`` ou
            ``"class_weight"``. Le ``"class_weight"`` ne modifie pas le dataset
            mais est calculé et exposé via ``self.class_weights`` pour usage
            dans la loss.
        subset: ``"all"`` (NORMAL + PNEUMONIA) ou ``"pneumonia_only"``
            (filtre les NORMAL — utile pour l'étage 2 d'un classifieur hiérarchique).
        label_mode:
            - ``"binary"``  : 0=NORMAL, 1=PNEUMONIA
            - ``"normal_virus"`` : 0=NORMAL, 1=VIRUS
            - ``"normal_bacteria"`` : 0=NORMAL, 1=BACTERIA
            - ``"subtype"`` : 0=VIRUS, 1=BACTERIA (impose subset="pneumonia_only")
            - ``"trinary"`` : 0=NORMAL, 1=VIRUS, 2=BACTERIA (impose n_classes=3)
        cache: si True, garde en RAM les images préchargées (gain x10 si re-utilisée).
        seed: pour reproductibilité (augmentations + balancing).
        verbose: si True, log les statistiques.
    """

    def __init__(
        self,
        root: str | Path,
        image_size: int = 64,
        output_format: OutputFormat = "flat",
        n_classes: int = 2,
        augmentations: list[str] | list[tuple[str, dict]] | None = None,
        balance_strategy: BalanceStrategy = None,
        subset: SubsetMode = "all",
        label_mode: LabelMode = "binary",
        cache: bool = True,
        seed: int = 42,
        verbose: bool = True,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.root = Path(root)
        self.image_size = image_size
        self.output_format = output_format
        self.n_classes = n_classes
        self.balance_strategy = balance_strategy
        self.subset = subset
        self.label_mode = label_mode
        self.cache = cache
        self.seed = seed
        self.verbose = verbose
        self.progress_callback = progress_callback

        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset introuvable : {self.root} — voir docs/INSTALL.md §5"
            )

        # Cohérence des paramètres
        if label_mode == "subtype" and subset != "pneumonia_only":
            raise ValueError("label_mode='subtype' exige subset='pneumonia_only'")
        if label_mode == "trinary" and n_classes != 3:
            raise ValueError("label_mode='trinary' exige n_classes=3")
        if output_format not in ("flat", "tensor3d"):
            raise ValueError(f"output_format invalide : {output_format}")

        # Pipeline d'augmentation
        self._augment_pipe: AugmentationPipeline | None = None
        if augmentations:
            normalized: list[tuple[str, dict]] = []
            for item in augmentations:
                if isinstance(item, str):
                    normalized.append((item, {}))
                else:
                    normalized.append((item[0], dict(item[1])))
            self._augment_pipe = AugmentationPipeline(normalized, seed=seed)

        # Inventaire des fichiers (chemin + label) — pas de chargement encore
        self._file_index: list[tuple[Path, int]] = self._build_index()

        # Application immédiate du balancing logique sur la liste d'index (Oversample/Undersample)
        if self.balance_strategy in ("oversample", "undersample"):
            y_labels = [label for _, label in self._file_index]
            if self.balance_strategy == "oversample":
                self._file_index, _ = oversample_minority(self._file_index, y_labels, seed=self.seed, verbose=self.verbose)
            else:
                self._file_index, _ = undersample_majority(self._file_index, y_labels, seed=self.seed, verbose=self.verbose)
        elif self.balance_strategy == "class_weight":
            from src.dataset.balancing import compute_class_weights
            y_labels = [label for _, label in self._file_index]
            self.class_weights = compute_class_weights(y_labels)
            if self.verbose:
                print(f"[loader] class_weights = {self.class_weights}")
        elif self.balance_strategy is not None:
            raise ValueError(f"balance_strategy invalide : {self.balance_strategy}")


        # Cache RAM optionnel : path -> image preprocessée (PIL)
        self._cache: dict[Path, Image.Image] = {}

        # Class weights (calculé au load si demandé)
        self.class_weights: dict[int, float] | None = None

    # --- Inventaire & labels --------------------------------------------

    def _detect_subtype(self, filename: str) -> int:
        """Détecte VIRUS (0) / BACTERIA (1) à partir du nom de fichier."""
        name = filename.lower()
        if "virus" in name:
            return 0
        if "bacteria" in name:
            return 1
        return -1  # inconnu

    def _list_images(self, folder: Path) -> list[Path]:
        if not folder.exists():
            return []
        return [
            p for p in folder.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

    def _build_index(self) -> list[tuple[Path, int]]:
        """Construit la liste des (chemin, label) selon subset + label_mode."""
        index: list[tuple[Path, int]] = []
        skipped_unknown_subtype = 0
        normal_dir = self.root / "NORMAL"
        pneumonia_dir = self.root / "PNEUMONIA"
        virus_dir = self.root / "VIRUS"
        bacteria_dir = self.root / "BACTERIA"

        # NORMAL
        if self.subset == "all" and self.label_mode != "subtype":
            for p in self._list_images(normal_dir):
                if self.label_mode in {"binary", "normal_virus", "normal_bacteria"}:
                    index.append((p, 0))
                elif self.label_mode == "trinary":
                    index.append((p, 0))  # NORMAL = 0

        # Prepared datasets may already expose subtype folders.
        if self.label_mode == "binary":
            for p in self._list_images(virus_dir) + self._list_images(bacteria_dir):
                index.append((p, 1))
        elif self.label_mode == "normal_virus":
            for p in self._list_images(virus_dir):
                index.append((p, 1))
        elif self.label_mode == "normal_bacteria":
            for p in self._list_images(bacteria_dir):
                index.append((p, 1))
        elif self.label_mode == "subtype":
            for p in self._list_images(virus_dir):
                index.append((p, 0))
            for p in self._list_images(bacteria_dir):
                index.append((p, 1))
        elif self.label_mode == "trinary":
            for p in self._list_images(virus_dir):
                index.append((p, 1))
            for p in self._list_images(bacteria_dir):
                index.append((p, 2))

        # Raw Kaggle shape: PNEUMONIA folder with subtype in filename.
        for p in self._list_images(pneumonia_dir):
            if self.label_mode == "binary":
                index.append((p, 1))
            elif self.label_mode == "normal_virus":
                sub = self._detect_subtype(p.name)
                if sub == 0:
                    index.append((p, 1))
                elif sub < 0:
                    skipped_unknown_subtype += 1
            elif self.label_mode == "normal_bacteria":
                sub = self._detect_subtype(p.name)
                if sub == 1:
                    index.append((p, 1))
                elif sub < 0:
                    skipped_unknown_subtype += 1
            elif self.label_mode == "subtype":
                sub = self._detect_subtype(p.name)
                if sub >= 0:
                    index.append((p, sub))
                else:
                    skipped_unknown_subtype += 1
            elif self.label_mode == "trinary":
                sub = self._detect_subtype(p.name)
                if sub == 0:
                    index.append((p, 1))  # VIRUS = 1
                elif sub == 1:
                    index.append((p, 2))  # BACTERIA = 2
                else:
                    skipped_unknown_subtype += 1

        if self.verbose:
            counts: dict[int, int] = {}
            for _, lab in index:
                counts[lab] = counts.get(lab, 0) + 1
            label_summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            print(
                f"[loader] root={self.root.name} subset={self.subset} "
                f"label_mode={self.label_mode} -> {len(index)} images ({label_summary})"
            )
            if skipped_unknown_subtype:
                print(
                    f"[loader] skipped_unknown_subtype={skipped_unknown_subtype} "
                    "(filename contains neither virus nor bacteria)"
                )
        return index

    # --- Chargement & preprocessing -------------------------------------

    def _load_image(self, path: Path) -> Image.Image:
        """Lit, convertit en niveaux de gris, redimensionne. Mise en cache si activée."""
        if self.cache and path in self._cache:
            return self._cache[path]
        img = Image.open(path).convert("L")
        fill = int(ImageStat.Stat(img).median[0])
        resized = ImageOps.contain(
            img,
            (self.image_size, self.image_size),
            method=Image.BILINEAR,
        )
        canvas = Image.new("L", (self.image_size, self.image_size), fill)
        canvas.paste(
            resized,
            ((self.image_size - resized.width) // 2, (self.image_size - resized.height) // 2),
        )
        img = canvas
        if self.cache:
            self._cache[path] = img
        return img

    def _to_output(self, img: Image.Image) -> list:
        """Convertit l'image PIL au format de sortie demandé."""
        # Pillow.Image.getdata() est la méthode standard — pas get_flattened_data()
        pixels = list(img.getdata())  # ints 0..255
        normalized = [p / 255.0 for p in pixels]

        if self.output_format == "flat":
            return normalized

        # tensor3d : (1, H, W)
        h = w = self.image_size
        channel = [normalized[i * w:(i + 1) * w] for i in range(h)]
        return [channel]

    # --- API publique ----------------------------------------------------

    def __len__(self) -> int:
        return len(self._file_index)

    def __getitem__(self, idx: int) -> tuple[list, int]:
        """Charge un échantillon à la volée (avec augmentation si configurée)."""
        path, label = self._file_index[idx]
        img = self._load_image(path)
        if self._augment_pipe is not None:
            img = self._augment_pipe(img)
        return self._to_output(img), label

    def load(self) -> tuple[list, list[int]]:
        """Pré-charge tout le dataset en mémoire (selon la liste d'index déjà équilibrée).

        Returns:
            (X, y) — listes de même longueur, prêtes à passer aux modèles.
        """
        X: list = []
        y: list[int] = []
        total = len(self)
        for i in range(total):
            xi, yi = self[i]
            X.append(xi)
            y.append(yi)
            if self.progress_callback is not None:
                self.progress_callback(i + 1, total, self._file_index[i][0], yi)

        return X, y
