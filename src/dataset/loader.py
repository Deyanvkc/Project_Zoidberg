"""Loader unifié pour le dataset chest_Xray.

À implémenter dans EPIC 1 / EPIC 2. Doit remplacer :
- ``conception/utils/data_loader.py``     (DataLoader, baseline)
- ``conception/utils/image_processor.py`` (ImageProcessor, MLP)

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

raise NotImplementedError("loader unifié — à implémenter dans EPIC 1/2")
