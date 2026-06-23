import numpy as np


class DropoutLayer:
    def __init__(self, dropout_rate):
        self.dropout_rate = float(dropout_rate)
        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0.0, 1.0).")
        self.keep_prob = np.float32(1.0 - self.dropout_rate)
        self.training = True
        self.mask = None

    def get_config(self) -> dict:
        return {"dropout_rate": self.dropout_rate}

    @classmethod
    def from_config(cls, cfg: dict) -> "DropoutLayer":
        return cls(dropout_rate=cfg["dropout_rate"])

    def set_training(self, training: bool) -> None:
        self.training = bool(training)

    def forward(self, input_data):
        values = np.asarray(input_data, dtype=np.float32)

        if not self.training or self.dropout_rate == 0.0:
            self.mask = None
            return values

        self.mask = (
            np.random.random_sample(values.shape) < float(self.keep_prob)
        ).astype(np.float32)
        return (values * self.mask) / self.keep_prob

    def backward(self, output_gradient):
        grads = np.asarray(output_gradient, dtype=np.float32)
        if self.mask is None:
            return grads
        return (grads * self.mask) / self.keep_prob

    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass
