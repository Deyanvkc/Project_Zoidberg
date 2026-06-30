# Metrics Rationale

This project evaluates pneumonia detection as a medical screening task, not as
a generic image classification leaderboard. The positive class is `PNEUMONIA`
and the most expensive error is a false negative: a sick patient classified as
`NORMAL`.

Code from scratch: [`src/metrics.py`](../src/metrics.py), with reference checks
in [`tests/test_metrics.py`](../tests/test_metrics.py).

## Why Accuracy Is Not Enough

The training split is about 74% `PNEUMONIA`. A model that always predicts
`PNEUMONIA` can therefore obtain a superficially decent accuracy without
learning a useful medical decision rule.

Errors are also asymmetric:

- False negative: a real pneumonia is missed. This is clinically expensive.
- False positive: a healthy patient is flagged. This usually means extra review.

So the final choice must prioritize `PNEUMONIA` recall, then check whether the
false-positive rate is acceptable.

## Implemented Metrics

| Metric | Question answered | Function |
|---|---|---|
| Accuracy | Overall percentage correct, used only as a sanity check | `accuracy` |
| Confusion matrix | Which classes are confused | `confusion_matrix` |
| Precision | Of predicted pneumonia cases, how many are real | `precision_recall_f1` |
| Recall | Of real pneumonia cases, how many are detected | `precision_recall_f1` |
| F1 | Harmonic mean of precision and recall | `precision_recall_f1` |
| Macro / weighted averages | Multi-class summaries | `precision_recall_f1` |
| ROC curve + AUC | Ranking quality across thresholds | `roc_curve`, `roc_auc` |
| PR curve + AP | Positive-class performance under imbalance | `precision_recall_curve`, `average_precision` |

`classification_report` combines these outputs in a JSON-compatible dict for
the API, notebooks, and final report.

## Primary Decision Rule

Use validation or cross-validation to select the model that gives the best
trade-off in this order:

1. High `PNEUMONIA` recall.
2. Acceptable `NORMAL` precision and false-positive rate.
3. Strong macro F1, so class imbalance is visible.
4. ROC-AUC and Average Precision as threshold-independent checks.
5. Accuracy only as a secondary sanity check.

The final report should then evaluate the selected checkpoint once on the
official `data/chest_xray/test` or `data/chest_Xray/test` split.

## What ROC-AUC Measures

The ROC curve evaluates every possible decision threshold:

- `FPR = FP / (FP + TN)` on the x-axis,
- `TPR = TP / (TP + FN)` on the y-axis.

The AUC is the area under that curve. A useful interpretation:

> AUC is the probability that a random positive sample receives a higher score
> than a random negative sample.

Meaning:

- `1.0`: perfect ranking,
- `0.5`: random ranking,
- `< 0.5`: inverted ranking.

ROC-AUC is useful because it does not lock the model to a `0.5` threshold.
That matters medically: after training, the threshold can be adjusted to favor
recall if false negatives are too costly.

## Average Precision

ROC-AUC can be optimistic on imbalanced datasets. Average Precision summarizes
the precision-recall curve, focusing on the positive class. For this project,
AP is a required companion to ROC-AUC, not a replacement for recall.

## Final Report Template

For every final algorithm row, include at least:

| Algorithm | Split protocol | Accuracy | Recall PNEUMONIA | Macro F1 | ROC-AUC | Average Precision | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---|

For the selected best model, also include:

- confusion matrix on the official test split,
- exact threshold if it differs from `0.5`,
- seed and hyperparameters used to train the checkpoint,
- short explanation of why the recall/precision trade-off is acceptable.
