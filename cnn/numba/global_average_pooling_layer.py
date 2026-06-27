import numpy as np


class GlobalAveragePoolingLayer:
    def __init__(self):
        self.input_shape = None

    def get_config(self) -> dict:
        return {}

    @classmethod
    def from_config(cls, cfg: dict) -> "GlobalAveragePoolingLayer":
        return cls()

    def forward(self, input_data):
        x = np.asarray(input_data, dtype=np.float32)
        self.input_shape = x.shape
        return x.mean(axis=(1, 2)).astype(np.float32)

    def backward(self, output_gradient):
        gradient = np.asarray(output_gradient, dtype=np.float32)
        depth, height, width = self.input_shape
        return np.ones((depth, height, width), dtype=np.float32) * gradient[:, None, None] / (height * width)

    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass
