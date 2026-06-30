import math
from enum import Enum


class ProblemType(str, Enum):
    REGRESSION = "regression"
    BINARY = "binary_classification"
    MULTI_CLASS = "multi_class_classification"
    MULTI_LABEL = "multi_label_classification"


class Helpers:
    def __init__(self, problem_type: ProblemType):
        self.problem_type = problem_type
        self._epsilon = 1e-12

    def _clip_probability(self, value):
        return min(max(value, self._epsilon), 1.0 - self._epsilon)

    def activate(self, logits):
        if self.problem_type == ProblemType.REGRESSION:
            return logits
        if self.problem_type in (ProblemType.BINARY, ProblemType.MULTI_LABEL):
            return self._sigmoid(logits)
        if self.problem_type == ProblemType.MULTI_CLASS:
            return self._softmax(logits)
        raise ValueError(f"Unsupported problem type: {self.problem_type}")

    def compute_error(self, y_prediction, y_true):
        if self.problem_type == ProblemType.REGRESSION:
            return {
                "loss": self._mean_squared_error(y_prediction, y_true),
                "derivative": self._mean_squared_error_derivative(y_prediction, y_true),
            }
        if self.problem_type == ProblemType.BINARY:
            return {
                "loss": self._average_binary_cross_entropy(y_prediction, y_true),
                "derivative": self._combined_sigmoid_binary_cross_entropy_derivative(y_prediction, y_true),
            }
        if self.problem_type == ProblemType.MULTI_CLASS:
            return {
                "loss": self._cross_entropy_loss(y_prediction, y_true),
                "derivative": self._combined_softmax_cross_entropy_derivative(y_prediction, y_true),
            }
        if self.problem_type == ProblemType.MULTI_LABEL:
            return {
                "loss": self._average_binary_cross_entropy(y_prediction, y_true),
                "derivative": self._combined_sigmoid_binary_cross_entropy_derivative(y_prediction, y_true),
            }
        raise ValueError(f"Unsupported problem type: {self.problem_type}")

    def _mean_squared_error(self, y_prediction, y_true):
        sum_diff_squared = 0
        value_nb = len(y_prediction)

        for value_index in range(value_nb):
            diff = y_prediction[value_index] - y_true[value_index]
            sum_diff_squared += diff * diff

        return sum_diff_squared / value_nb

    def _mean_squared_error_derivative(self, y_prediction, y_true):
        mse_derivatives = []
        value_nb = len(y_prediction)

        for value_index in range(value_nb):
            diff = y_prediction[value_index] - y_true[value_index]
            mse_derivatives.append(2 * diff / value_nb)

        return mse_derivatives

    def _cross_entropy_loss(self, y_prediction, y_true):
        sum_entropy_loss = 0
        value_nb = len(y_prediction)

        for value_index in range(value_nb):
            prediction = self._clip_probability(y_prediction[value_index])
            sum_entropy_loss += y_true[value_index] * math.log(prediction)

        return -sum_entropy_loss / value_nb

    def _cross_entropy_loss_derivative(self, y_prediction, y_true):
        entropy_losses = []

        for value_index in range(len(y_prediction)):
            prediction = self._clip_probability(y_prediction[value_index])
            entropy_losses.append(-y_true[value_index] / prediction)

        return entropy_losses

    def _combined_softmax_cross_entropy_derivative(self, y_prediction, y_true):
        results = []
        value_nb = len(y_prediction)

        for value_index in range(value_nb):
            results.append(y_prediction[value_index] - y_true[value_index])

        return results

    def _average_binary_cross_entropy(self, y_prediction, y_true):
        sum_bce = 0
        value_nb = len(y_prediction)

        for value_index in range(value_nb):
            prediction = self._clip_probability(y_prediction[value_index])
            sum_bce += (
                y_true[value_index] * math.log(prediction)
                + (1 - y_true[value_index]) * math.log(1 - prediction)
            )

        return -sum_bce / value_nb

    def _binary_cross_entropy_derivative(self, y_prediction, y_true):
        bce_derivatives = []
        value_nb = len(y_prediction)

        for value_index in range(value_nb):
            prediction = self._clip_probability(y_prediction[value_index])
            true_value = y_true[value_index]
            bce_derivatives.append(
                ((1 - true_value) / (1 - prediction) - true_value / prediction) / value_nb
            )

        return bce_derivatives

    def _combined_sigmoid_binary_cross_entropy_derivative(self, y_prediction, y_true):
        value_nb = len(y_prediction)
        return [(y_prediction[i] - y_true[i]) / value_nb for i in range(value_nb)]

    def _sigmoid(self, logits):
        logits_activated = []
        for value in logits:
            try:
                if value >= 0:
                    z = math.exp(-value)
                    logits_activated.append(1 / (1 + z))
                else:
                    z = math.exp(value)
                    logits_activated.append(z / (1 + z))
            except OverflowError:
                logits_activated.append(0.0) if value < 0 else logits_activated.append(1.0)

        return logits_activated

    def _softmax(self, logits):
        max_value = max(logits)
        exps = [math.exp(value - max_value) for value in logits]
        sum_exps = sum(exps)

        return [v / sum_exps for v in exps]
