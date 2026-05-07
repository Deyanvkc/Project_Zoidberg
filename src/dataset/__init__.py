"""Pipeline data unifié pour le projet Zoidberg 2.0.

Modules :
- ``loader``       : interface principale de chargement (à implémenter — EPIC 1)
- ``augmentation`` : rotations, blur, contraste... (à implémenter — EPIC 2)
- ``balancing``    : oversample / undersample / class weights (à implémenter — EPIC 2)
- ``splits``       : split stratifié train/val/test + KFold (à implémenter — EPIC 2)

Modules legacy (à migrer dans EPIC 2) :
- ``_legacy_data_loader``     : DataLoader hérité de la baseline
- ``_legacy_image_processor`` : ImageProcessor hérité du MLP
"""
