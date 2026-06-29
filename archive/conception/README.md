# Legacy Training Scripts

This folder is kept as historical project material only.

Current training entry points live in `scripts/`:

- `scripts/train_baseline.py`
- `scripts/train_mlp.py`
- `scripts/train_cnn.py`

Those wrappers load the current dataset pipeline, save checkpoints under
`checkpoints/`, and append run metrics to `experiments/runs.csv`.

Do not use the scripts in `conception/` for final experiments or report
figures unless you are intentionally reproducing older work.
