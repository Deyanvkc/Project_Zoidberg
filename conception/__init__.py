"""Code legacy — scripts d'entraînement / d'évaluation hérités.

Ces scripts continuent de fonctionner pendant la phase de migration vers
``src/``. Ils délèguent aux modèles ``src.models.baseline`` et
``src.models.mlp`` ainsi qu'aux helpers ``src._legacy.*`` et
``src.dataset._legacy_*``.

À terme, ces scripts seront remplacés par les CLI wrappers de ``scripts/``.
"""
