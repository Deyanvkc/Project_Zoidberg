import numpy as np
from numba import cuda

try:
    from .kernels import flatten_backward_kernel, flatten_forward_kernel
except ImportError:
    from kernels import flatten_backward_kernel, flatten_forward_kernel


class FlattenLayer:
    def __init__(self):
        self.input_data = []

    def get_config(self) -> dict:
        return {}

    @classmethod
    def from_config(cls, cfg: dict) -> "FlattenLayer":
        return cls()

    def forward(self, input_data):
        self.input_data = np.asarray(input_data, dtype=np.float32)

        self.input_depth = self.input_data.shape[0]
        self.input_height = self.input_data.shape[1]
        self.input_width = self.input_data.shape[2]

        flatten_values = np.zeros(
            (self.input_depth * self.input_height * self.input_width,),
            dtype=np.float32,
        )

        d_input_data = cuda.to_device(self.input_data)
        d_flatten_values = cuda.to_device(flatten_values)

        threads_per_block = 256
        blocks_per_grid = (flatten_values.size + threads_per_block - 1) // threads_per_block

        flatten_forward_kernel[blocks_per_grid, threads_per_block](
            d_input_data,
            d_flatten_values,
        )

        return d_flatten_values.copy_to_host()

    def backward(self, output_gradient):
        output_gradient = np.asarray(output_gradient, dtype=np.float32)

        input_gradient = np.zeros(
            (self.input_depth, self.input_height, self.input_width),
            dtype=np.float32,
        )

        d_output_gradient = cuda.to_device(output_gradient)
        d_input_gradient = cuda.to_device(input_gradient)

        threads_per_block = 256
        blocks_per_grid = (output_gradient.size + threads_per_block - 1) // threads_per_block

        flatten_backward_kernel[blocks_per_grid, threads_per_block](
            d_output_gradient,
            d_input_gradient,
        )

        return d_input_gradient.copy_to_host()

    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass


# Backward-compatible alias with the previous typoed class name.
class FlatterLayer(FlattenLayer):
    pass
