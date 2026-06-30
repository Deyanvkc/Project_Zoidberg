import math
from random import uniform

import numpy as np
from numba import cuda

try:
    from .kernels import (
        fc_forward_kernel,
        fc_input_gradient_kernel,
        fc_weight_gradient_kernel,
        fc_weight_update_kernel,
        vector_update_kernel,
    )
except ImportError:
    from kernels import (
        fc_forward_kernel,
        fc_input_gradient_kernel,
        fc_weight_gradient_kernel,
        fc_weight_update_kernel,
        vector_update_kernel,
    )


class FullyConnectedLayer:
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size
        self.input_data = []

        limit = math.sqrt(6.0 / input_size)
        self.weights = np.array(
            [[uniform(-limit, limit) for __ in range(output_size)] for _ in range(input_size)],
            dtype=np.float32,
        )
        self.biases = np.zeros((output_size,), dtype=np.float32)

    def get_config(self) -> dict:
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "weights": self.weights.tolist(),
            "biases": self.biases.tolist(),
        }

    @classmethod
    def from_config(cls, cfg: dict) -> "FullyConnectedLayer":
        layer = cls(
            input_size=cfg["input_size"],
            output_size=cfg["output_size"],
        )
        layer.weights = np.asarray(cfg["weights"], dtype=np.float32)
        layer.biases = np.asarray(cfg["biases"], dtype=np.float32)
        return layer

    def forward(self, input_data):
        self.input_data = np.asarray(input_data, dtype=np.float32)
        result = np.zeros((self.output_size,), dtype=np.float32)

        d_weights = cuda.to_device(self.weights)
        d_biases = cuda.to_device(self.biases)
        d_input_data = cuda.to_device(self.input_data)
        d_result = cuda.to_device(result)

        threads_per_block = 256
        blocks_per_grid = (self.output_size + threads_per_block - 1) // threads_per_block

        fc_forward_kernel[blocks_per_grid, threads_per_block](
            d_weights,
            d_biases,
            d_input_data,
            d_result,
        )

        return d_result.copy_to_host()

    def backward(self, output_gradient):
        output_gradient = np.asarray(output_gradient, dtype=np.float32)

        self.bias_gradient = output_gradient.copy()
        self.weight_gradient = np.zeros((self.input_size, self.output_size), dtype=np.float32)
        self.input_gradient = np.zeros((self.input_size,), dtype=np.float32)

        d_input_data = cuda.to_device(self.input_data)
        d_output_gradient = cuda.to_device(output_gradient)

        d_weight_gradient = cuda.to_device(self.weight_gradient)

        threads_per_block_2d = (16, 16)
        blocks_per_grid_2d = (
            (self.input_size + threads_per_block_2d[0] - 1) // threads_per_block_2d[0],
            (self.output_size + threads_per_block_2d[1] - 1) // threads_per_block_2d[1],
        )

        fc_weight_gradient_kernel[blocks_per_grid_2d, threads_per_block_2d](
            d_input_data,
            d_output_gradient,
            d_weight_gradient,
        )
        self.weight_gradient = d_weight_gradient.copy_to_host()

        d_weights = cuda.to_device(self.weights)
        d_input_gradient = cuda.to_device(self.input_gradient)

        threads_per_block_1d = 256
        blocks_per_grid_1d = (self.input_size + threads_per_block_1d - 1) // threads_per_block_1d

        fc_input_gradient_kernel[blocks_per_grid_1d, threads_per_block_1d](
            d_weights,
            d_output_gradient,
            d_input_gradient,
        )
        self.input_gradient = d_input_gradient.copy_to_host()

        return self.input_gradient

    def update(self, learning_rate):
        learning_rate = np.float32(learning_rate)

        d_biases = cuda.to_device(self.biases)
        d_bias_gradient = cuda.to_device(self.bias_gradient)

        threads_per_block_1d = 256
        blocks_per_grid_bias = (self.biases.size + threads_per_block_1d - 1) // threads_per_block_1d

        vector_update_kernel[blocks_per_grid_bias, threads_per_block_1d](
            d_biases,
            d_bias_gradient,
            learning_rate,
        )
        self.biases = d_biases.copy_to_host()

        d_weights = cuda.to_device(self.weights)
        d_weight_gradient = cuda.to_device(self.weight_gradient)

        threads_per_block_2d = (16, 16)
        blocks_per_grid_2d = (
            (self.input_size + threads_per_block_2d[0] - 1) // threads_per_block_2d[0],
            (self.output_size + threads_per_block_2d[1] - 1) // threads_per_block_2d[1],
        )

        fc_weight_update_kernel[blocks_per_grid_2d, threads_per_block_2d](
            d_weights,
            d_weight_gradient,
            learning_rate,
        )
        self.weights = d_weights.copy_to_host()

    # --- Mini-batch gradient accumulation ---

    def zero_grad(self) -> None:
        """Reset accumulated gradients to zero. Call before each mini-batch."""
        import numpy as np
        self._acc_weight_gradient = np.zeros((self.input_size, self.output_size), dtype=np.float32)
        self._acc_bias_gradient = np.zeros((self.output_size,), dtype=np.float32)
        self._acc_count = 0

    def accumulate_grad(self) -> None:
        """Add the current backward() gradients into the accumulators."""
        if not hasattr(self, "_acc_weight_gradient"):
            self.zero_grad()
        self._acc_weight_gradient += self.weight_gradient
        self._acc_bias_gradient += self.bias_gradient
        self._acc_count += 1

    def update_accumulated(self, learning_rate) -> None:
        """Apply averaged accumulated gradients then reset."""
        if not hasattr(self, "_acc_weight_gradient") or self._acc_count == 0:
            return
        n = self._acc_count
        # Temporarily set gradients to the averaged batch gradient, then call
        # the existing GPU update path so we don't duplicate kernel logic.
        saved_wg, saved_bg = self.weight_gradient, self.bias_gradient
        self.weight_gradient = self._acc_weight_gradient / n
        self.bias_gradient = self._acc_bias_gradient / n
        self.update(learning_rate)
        self.weight_gradient, self.bias_gradient = saved_wg, saved_bg
        self.zero_grad()