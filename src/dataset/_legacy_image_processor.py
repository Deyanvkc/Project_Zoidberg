"""ImageProcessor legacy hérité de la branche MLP.

⚠️ Ce module est déprécié. Utiliser :

    from src.dataset.loader import PneumoniaDataset

    ds = PneumoniaDataset(root="data/chest_xray/train", output_format="flat",
                          augmentations=["rotation", "contrast"])
    X, y = ds.load()

Conservé temporairement pour ne pas casser ``conception/mlp_fs/*.py`` le temps
de leur migration vers le nouveau loader.
"""
import os
import sys
import warnings

from PIL import Image  # package PILLOW pour le traitement d'image

# On ajoute la racine du dépôt à sys.path pour que les helpers legacy restent importables.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src._legacy.math_utils import MathUtils


warnings.warn(
    "src.dataset._legacy_image_processor est déprécié — utiliser "
    "src.dataset.loader.PneumoniaDataset à la place.",
    DeprecationWarning,
    stacklevel=2,
)


class ImageProcessor:
    # on aplatit les images (avec option d'augmentation)
    @staticmethod
    def conversion_img(path, data_list, target, augment=False):
        for image in data_list:
            if image.startswith('.'):
                continue
            complete_path = os.path.join(path, image)

            # Image originale
            img = Image.open(complete_path).convert('L').resize((64, 64))
            # getdata() est la méthode standard Pillow (toujours disponible).
            pixels = list(img.getdata())
            pixels = MathUtils.divisionPixel(pixels)
            target.append(pixels)

            # Si augment est true, on ajoute le miroir
            if augment:
                img_reverse = img.transpose(Image.FLIP_LEFT_RIGHT)
                pixels_reverse = list(img_reverse.getdata())
                pixels_reverse = MathUtils.divisionPixel(pixels_reverse)
                target.append(pixels_reverse)
