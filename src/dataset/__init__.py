"""Pipeline data unifié pour le projet Zoidberg 2.0.

Modules à venir :
- ``loader``       : interface principale de chargement
- ``augmentation`` : rotations, blur, contraste...
- ``balancing``    : oversample / undersample / class weights
- ``splits``       : split stratifié train/val/test + KFold

Modules legacy (à fusionner dans le loader unifié) :
- ``_legacy_data_loader``     : DataLoader hérité de la baseline
- ``_legacy_image_processor`` : ImageProcessor hérité du MLP
"""
