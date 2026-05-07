import os
import sys

from PIL import Image  # package PILLOW pour le traitement d'image

# On ajoute la racine du dépôt à sys.path pour que les helpers legacy restent importables.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src._legacy.math_utils import MathUtils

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
            pixels = list(img.get_flattened_data())
            pixels = MathUtils.divisionPixel(pixels)
            target.append(pixels)

            # Si augment est true, on ajoute le miroir
            if augment:
                img_reverse = img.transpose(Image.FLIP_LEFT_RIGHT)
                pixels_reverse = list(img_reverse.get_flattened_data())
                pixels_reverse = MathUtils.divisionPixel(pixels_reverse)
                target.append(pixels_reverse)
