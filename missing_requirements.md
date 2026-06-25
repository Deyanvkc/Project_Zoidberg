# Missing Requirements And Implementation Gaps

This checklist compares the current repository against the `project-2.pdf`
requirements for Zoidberg 2.0. It includes both missing deliverables and code
areas that need edits or unification before the project is coherent end to end.

## Assignment Deliverables Missing

- [ ] Final synthesis PDF is missing.
  - Required by the subject: a PDF document summarizing results and figures.
  - Expected output example: `docs/REPORT.pdf` or `docs/SYNTHESIS.pdf`.

- [ ] Final HTML proof/report is missing.
  - Required by the subject: an HTML file proving results without rerunning code.
  - `scripts/generate_report.py` exists, but `docs/REPORT.html` is not present.

- [ ] Most notebooks are not executed and do not contain final outputs.
  - `notebooks/03_baseline_lr.ipynb`: not executed.
  - `notebooks/04_mlp.ipynb`: not executed.
  - `notebooks/05_cnn.ipynb`: not executed.
  - `notebooks/07_cross_validation.ipynb`: not executed.
  - `notebooks/08_final_comparison.ipynb`: not executed.
  - `notebooks/09_failure_analysis.ipynb`: not executed.
  - Only the EDA and augmentation notebooks appear to contain substantial outputs.

- [ ] Notebook output artefacts are missing.
  - No committed `notebooks/outputs/` directory was found.
  - Expected artefacts include figures, CSV inventories, metrics tables, confusion
    matrices, ROC/PR plots, and final comparison charts.

- [ ] Consolidated experiment results are missing.
  - No `report/cv_results.json`.
  - No `experiments/runs.csv`.
  - No final metrics table with all algorithms.

## Required Methodology Gaps

- [ ] Train-validation-test procedure is not cleanly demonstrated.
  - The repo has split helpers in `src/dataset/splits.py`.
  - The final notebooks/report still need to show a reproducible
    train/validation/test workflow.
  - The official Kaggle `val/` split is too small, so the report should clearly
    document the chosen stratified validation split from `train/`.

- [ ] Cross-validation is implemented but not evidenced by results.
  - `src/cross_validation.py` exists.
  - `scripts/compare_algos.py` exists.
  - Missing: executed K-fold results and mean +/- std table in final report.

- [ ] Comparison with simple train/test split is missing.
  - The subject explicitly requires comparison against a simple train/test split.
  - Missing final table such as:
    - algorithm,
    - simple train/test metrics,
    - K-fold mean +/- std,
    - interpretation of differences.

- [ ] Hyperparameter tuning is not proven.
  - Notebooks mention scans, PCA, activation comparisons, augmentation, and
    balancing, but most are not executed.
  - Missing: a concrete tuning table using one dataset/split, with selected
    hyperparameters justified.

- [ ] Final algorithm comparison is not materialized.
  - The project must explore and compare various methods.
  - Code exists for LR, MLP, CNN, and hierarchical variants.
  - Missing: final executed comparison across the chosen methods.

## Metrics And Evaluation Gaps

- [ ] ROC-AUC requirement is implemented but not finally reported.
  - `src/metrics.py` implements ROC-AUC and Average Precision.
  - Missing final ROC-AUC values in a consolidated report.

- [ ] Failure analysis is not executed.
  - `notebooks/09_failure_analysis.ipynb` exists but is not executed.
  - Missing: examples of false negatives/false positives and discussion of
    possible dataset bias or model limitations.

## Model Artefact Gaps

- [ ] Final pneumonia CNN checkpoint is missing.
  - Found `checkpoints/mnist_cnn.json`.
  - No final checkpoint such as `checkpoints/cnn/cnn_pneumonia_aug_balance.json`.

- [ ] Save/load proof is incomplete for final models.
  - The subject mentions saving trained algorithms and loading them to reproduce
    results.
  - Missing final evidence that each selected model can be saved, reloaded, and
    evaluated with identical metrics.

## Code Unification And Architecture Gaps

## ML Testing And Reproducibility Gaps

- [ ] The subject's "testing" requirement is not fully evidenced.
  - In the PDF, testing means ML evaluation: train/validation/test splits,
    simple train/test comparison, and cross-validation.
  - It does not refer to `pytest` or software unit tests.

- [ ] Final test-set evaluation is missing for the selected best model.
  - The final report should clearly say which checkpoint/model was selected
    using validation or cross-validation, then report metrics once on the held
    out test set.

## Bonus/Optional Items Not Completed Or Not Proven

- [ ] Three-class pneumonia classification is implemented in concept but not
  proven by final executed results.
  - `n_classes=3`, trinary labels, and hierarchical code exist.
  - Missing final metrics comparing:
    - flat 3-class softmax,
    - hierarchical NORMAL -> VIRUS/BACTERIA cascade.

- [ ] CNN/Numba CUDA backend exists but is not proven in final runs.
  - The repo includes `cnn/numba/`.
  - Missing final benchmark or result proving the accelerated backend works in
    the delivery environment.

## Suggested Minimum Work To Close The Subject

1. Execute the LR, MLP, CNN, cross-validation, final comparison, and failure
   analysis notebooks.
2. Generate and commit `notebooks/outputs/` with final figures and tables.
3. Run `scripts/compare_algos.py` and save `report/cv_results.json`.
4. Produce final pneumonia checkpoints under `checkpoints/`.
5. Generate `docs/REPORT.html`.
6. Export a final synthesis PDF.
7. Clean remaining stale docs.
8. Optionally verify the repo's software tests separately from the ML
   evaluation required by the PDF.
