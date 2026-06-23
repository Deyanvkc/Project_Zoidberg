# Metrics Rationale

This project evaluates pneumonia detection as a medical screening task, not as
a generic image classification leaderboard. The positive class is `PNEUMONIA`
and the most expensive error is a false negative: a sick patient classified as
`NORMAL`.

## Primary Decision Rule

Use validation or cross-validation to select the model that gives the best
trade-off in this order:

1. High `PNEUMONIA` recall.
2. Acceptable `NORMAL` precision and false-positive rate.
3. Strong macro F1, so the minority class is not hidden by class imbalance.
4. ROC-AUC and Average Precision as threshold-independent checks.
5. Accuracy only as a secondary sanity check.

The final report should then evaluate the selected checkpoint once on
`data/chest_xray/test`.

## Why Accuracy Is Not Enough

The training split is imbalanced: about three quarters of the images are
`PNEUMONIA`. A model that predicts `PNEUMONIA` for every image can look
reasonable by accuracy, while being clinically useless for identifying healthy
patients and calibrating decisions. Conversely, a high-accuracy model can still
miss too many pneumonia cases if its errors concentrate on the positive class.

## Required Metrics

`PNEUMONIA` recall:

Measures the fraction of true pneumonia images detected by the model. This is
the first metric to inspect because false negatives are the highest-risk error.

Macro F1:

Averages F1 per class without weighting by support. This prevents the larger
`PNEUMONIA` class from dominating the score and makes class imbalance visible.

Weighted F1:

Useful as a distribution-aware summary, but it should not replace macro F1 in
the final comparison.

ROC-AUC:

Checks whether the model ranks pneumonia images above normal images across
thresholds. It is useful for threshold selection, but it can look optimistic on
imbalanced data.

Average Precision:

Summarizes the precision-recall curve and is often more informative than
ROC-AUC for imbalanced binary classification.

Confusion matrix:

Must be shown for the final selected model. It makes false negatives and false
positives explicit instead of hiding them inside aggregate scores.

## Final Report Template

For every final algorithm row, include at least:

| Algorithm | Split protocol | Accuracy | Recall PNEUMONIA | Macro F1 | ROC-AUC | Average Precision | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---|

For the selected best model, also include:

- the confusion matrix on the official test split,
- the exact threshold if it differs from `0.5`,
- the seed and hyperparameters used to train the checkpoint,
- a short explanation of why the chosen recall/precision trade-off is acceptable.
