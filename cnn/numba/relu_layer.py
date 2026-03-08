import numpy as np
from numba import cuda

try:
    from .kernels import relu_backward_kernel, relu_forward_kernel
except ImportError:
    from kernels import relu_backward_kernel, relu_forward_kernel


class ReLULayer:
    def __init__(self):
        self.input_data = []

    def forward(self, input_data):
        self.input_data = np.asarray(input_data, dtype=np.float32)
        activated_input = np.zeros_like(self.input_data, dtype=np.float32)

        d_input_data = cuda.to_device(self.input_data)
        d_activated_input = cuda.to_device(activated_input)

        threads_per_block = 256
        blocks_per_grid = (self.input_data.size + threads_per_block - 1) // threads_per_block

        relu_forward_kernel[blocks_per_grid, threads_per_block](
            d_input_data,
            d_activated_input,
        )

        return d_activated_input.copy_to_host()

    def backward(self, output_gradient: list):
        output_gradient = np.asarray(output_gradient, dtype=np.float32)
        input_gradient = np.zeros_like(output_gradient, dtype=np.float32)

        d_input_data = cuda.to_device(self.input_data)
        d_output_gradient = cuda.to_device(output_gradient)
        d_input_gradient = cuda.to_device(input_gradient)

        threads_per_block = 256
        blocks_per_grid = (output_gradient.size + threads_per_block - 1) // threads_per_block

        relu_backward_kernel[blocks_per_grid, threads_per_block](
            d_input_data,
            d_output_gradient,
            d_input_gradient,
        )

        return d_input_gradient.copy_to_host()

    def update(self, learning_rate):
        pass
