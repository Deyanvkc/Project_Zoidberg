"""Loader unifié pour le dataset chest_Xray.

Doit remplacer :
- ``src/dataset/_legacy_data_loader.py``     (DataLoader, baseline)
- ``src/dataset/_legacy_image_processor.py`` (ImageProcessor, MLP)

API cible :

    from src.dataset.loader import load_pneumonia

    X_train, y_train = load_pneumonia(
        split="train",
        output_format="flat" | "tensor3d",
        image_size=64,
        n_classes=2,
        augment=False,
    )
"""

raise NotImplementedError("loader unifié — à implémenter")
