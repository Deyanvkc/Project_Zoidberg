import os
from PIL import Image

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
            pixels = list(img.get_flattened_data())
            pixels = DataLoader.division_pixel(pixels)
            target.append(pixels)

            # Si augment est true, on ajoute le miroir
            if augment:
                img_reverse = img.transpose(Image.FLIP_LEFT_RIGHT)
                pixels_reverse = list(img_reverse.get_flattened_data())
                pixels_reverse = DataLoader.division_pixel(pixels_reverse)
                target.append(pixels_reverse)