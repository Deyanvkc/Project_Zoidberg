import numpy as np
from numba import cuda

try:
    from .kernels import relu_backward_kernel, relu_forward_kernel
except ImportError:
    from kernels import relu_backward_kernel, relu_forward_kernel


class ReLULayer:
    def __init__(self):
        self.input_data = []

    def get_config(self) -> dict:
        return {}

    @classmethod
    def from_config(cls, cfg: dict) -> "ReLULayer":
        return cls()

    def forward(self, input_data):
        self.input_data = np.asarray(input_data, dtype=np.float32)
        activated_input = np.zeros_like(self.input_data, dtype=np.float32)

        flat_input = self.input_data.ravel()
        flat_output = activated_input.ravel()

        d_input_data = cuda.to_device(flat_input)
        d_activated_input = cuda.to_device(flat_output)

        threads_per_block = 256
        blocks_per_grid = (flat_input.size + threads_per_block - 1) // threads_per_block

        relu_forward_kernel[blocks_per_grid, threads_per_block](
            d_input_data,
            d_activated_input,
        )

        return d_activated_input.copy_to_host().reshape(self.input_data.shape)

    def backward(self, output_gradient: list):
        output_gradient = np.asarray(output_gradient, dtype=np.float32)
        input_gradient = np.zeros_like(output_gradient, dtype=np.float32)
        orig_shape = output_gradient.shape

        flat_input = self.input_data.ravel()
        flat_output_grad = output_gradient.ravel()
        flat_input_grad = input_gradient.ravel()

        d_input_data = cuda.to_device(flat_input)
        d_output_gradient = cuda.to_device(flat_output_grad)
        d_input_gradient = cuda.to_device(flat_input_grad)

        threads_per_block = 256
        blocks_per_grid = (flat_output_grad.size + threads_per_block - 1) // threads_per_block

        relu_backward_kernel[blocks_per_grid, threads_per_block](
            d_input_data,
            d_output_gradient,
            d_input_gradient,
        )

        return d_input_gradient.copy_to_host().reshape(orig_shape)

    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass