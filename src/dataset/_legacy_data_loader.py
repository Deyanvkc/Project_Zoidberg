"""DataLoader legacy hérité de la branche baseline.

⚠️ Ce module est déprécié. Utiliser :

    from src.dataset.loader import PneumoniaDataset

    ds = PneumoniaDataset(root="data/chest_xray/train", output_format="flat")
    X, y = ds.load()

Conservé temporairement pour ne pas casser ``conception/baseline_fs/{trainer,tester}.py``
le temps de leur migration vers le nouveau loader.
"""
import os
import warnings

from PIL import Image


warnings.warn(
    "src.dataset._legacy_data_loader est déprécié — utiliser "
    "src.dataset.loader.PneumoniaDataset à la place.",
    DeprecationWarning,
    stacklevel=2,
)


class DataLoader:
    @staticmethod
    def division_pixel(pixels):
        for i in range(len(pixels)):
            pixels[i] = pixels[i] / 255
        return pixels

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
            pixels = DataLoader.division_pixel(pixels)
            target.append(pixels)

            # Si augment est true, on ajoute le miroir
            if augment:
                img_reverse = img.transpose(Image.FLIP_LEFT_RIGHT)
                pixels_reverse = list(img_reverse.getdata())
                pixels_reverse = DataLoader.division_pixel(pixels_reverse)
                target.append(pixels_reverse)
