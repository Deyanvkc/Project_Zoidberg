import math
from random import uniform

import numpy as np
from numba import cuda

try:
    from .kernels import (
        conv_bias_gradient_kernel,
        conv_filter_gradient_kernel,
        conv_filter_update_kernel,
        conv_forward_kernel,
        conv_input_gradient_kernel,
        vector_update_kernel,
    )
except ImportError:
    from kernels import (
        conv_bias_gradient_kernel,
        conv_filter_gradient_kernel,
        conv_filter_update_kernel,
        conv_forward_kernel,
        conv_input_gradient_kernel,
        vector_update_kernel,
    )


class ConvolutionalLayer:
    def __init__(self, nb_filters, filter_size, input_depth):
        self.input_data = []
        self.nb_filters = nb_filters
        self.filter_size = filter_size
        self.input_depth = input_depth
        self.nb_channel = 0

        limit = math.sqrt(6.0 / (self.input_depth * self.filter_size * self.filter_size))
        self.biases = np.zeros((self.nb_filters,), dtype=np.float32)
        self.filters = np.array(
            [
                [
                    [
                        [uniform(-limit, limit) for _ in range(self.filter_size)]
                        for __ in range(self.filter_size)
                    ]
                    for ___ in range(self.input_depth)
                ]
                for ____ in range(self.nb_filters)
            ],
            dtype=np.float32,
        )

    def get_config(self) -> dict:
        return {
            "nb_filters": self.nb_filters,
            "filter_size": self.filter_size,
            "input_depth": self.input_depth,
            "filters": self.filters.tolist(),
            "biases": self.biases.tolist(),
        }

    @classmethod
    def from_config(cls, cfg: dict) -> "ConvolutionalLayer":
        layer = cls(
            nb_filters=cfg["nb_filters"],
            filter_size=cfg["filter_size"],
            input_depth=cfg["input_depth"],
        )
        layer.filters = np.asarray(cfg["filters"], dtype=np.float32)
        layer.biases = np.asarray(cfg["biases"], dtype=np.float32)
        return layer

    def forward(self, input_data):
        self.input_data = np.asarray(input_data, dtype=np.float32)
        self.nb_channel = len(self.input_data)

        input_height = self.input_data.shape[1]
        input_width = self.input_data.shape[2]

        output_height = input_height - self.filter_size + 1
        output_width = input_width - self.filter_size + 1

        feature_map = np.zeros(
            (self.nb_filters, output_height, output_width),
            dtype=np.float32,
        )

        threads_per_block = (16, 16, 1)
        blocks_per_grid = (
            (output_width + threads_per_block[0] - 1) // threads_per_block[0],
            (output_height + threads_per_block[1] - 1) // threads_per_block[1],
            self.nb_filters,
        )

        d_filters = cuda.to_device(self.filters)
        d_input = cuda.to_device(self.input_data)
        d_biases = cuda.to_device(self.biases)
        d_feature_map = cuda.to_device(feature_map)

        conv_forward_kernel[blocks_per_grid, threads_per_block](
            d_filters,
            d_input,
            d_biases,
            d_feature_map,
        )

        return d_feature_map.copy_to_host()

    def backward(self, output_gradient):
        output_gradient = np.asarray(output_gradient, dtype=np.float32)

        self.bias_gradient = np.zeros((self.nb_filters,), dtype=np.float32)

        threads_per_block_2d = (16, 16, 1)
        blocks_per_grid_2d = (
            (output_gradient.shape[2] + threads_per_block_2d[0] - 1) // threads_per_block_2d[0],
            (output_gradient.shape[1] + threads_per_block_2d[1] - 1) // threads_per_block_2d[1],
            output_gradient.shape[0],
        )

        d_output_gradient = cuda.to_device(output_gradient)
        d_bias_gradient = cuda.to_device(self.bias_gradient)

        conv_bias_gradient_kernel[blocks_per_grid_2d, threads_per_block_2d](
            d_output_gradient,
            d_bias_gradient,
        )
        self.bias_gradient = d_bias_gradient.copy_to_host()

        self.filter_gradients = np.zeros(
            (self.nb_filters, self.nb_channel, self.filter_size, self.filter_size),
            dtype=np.float32,
        )

        d_input = cuda.to_device(self.input_data)
        d_filter_gradients = cuda.to_device(self.filter_gradients)

        filter_grad_total = (
            self.nb_filters
            * self.nb_channel
            * self.filter_size
            * self.filter_size
        )
        threads_per_block_1d = 256
        blocks_per_grid_1d = (filter_grad_total + threads_per_block_1d - 1) // threads_per_block_1d

        conv_filter_gradient_kernel[blocks_per_grid_1d, threads_per_block_1d](
            d_output_gradient,
            d_input,
            d_filter_gradients,
        )
        self.filter_gradients = d_filter_gradients.copy_to_host()

        input_height = self.input_data.shape[1]
        input_width = self.input_data.shape[2]
        output_gradient_height = output_gradient.shape[1]
        output_gradient_width = output_gradient.shape[2]

        output_height = input_height - output_gradient_height + 1
        output_width = input_width - output_gradient_width + 1

        self.input_gradient = np.zeros(
            (self.nb_channel, input_height, input_width),
            dtype=np.float32,
        )

        d_filters = cuda.to_device(self.filters)
        d_input_gradient = cuda.to_device(self.input_gradient)

        input_grad_total = (
            self.nb_filters
            * self.nb_channel
            * self.filter_size
            * self.filter_size
            * output_height
            * output_width
        )
        blocks_per_grid_input = (input_grad_total + threads_per_block_1d - 1) // threads_per_block_1d

        conv_input_gradient_kernel[blocks_per_grid_input, threads_per_block_1d](
            d_filters,
            d_output_gradient,
            d_input_gradient,
            output_height,
            output_width,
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

        d_filters = cuda.to_device(self.filters)
        d_filter_gradients = cuda.to_device(self.filter_gradients)

        filter_update_total = (
            self.nb_filters
            * self.nb_channel
            * self.filter_size
            * self.filter_size
        )
        blocks_per_grid_filters = (filter_update_total + threads_per_block_1d - 1) // threads_per_block_1d

        conv_filter_update_kernel[blocks_per_grid_filters, threads_per_block_1d](
            d_filters,
            d_filter_gradients,
            learning_rate,
            self.nb_channel,
        )
        self.filters = d_filters.copy_to_host()

    # --- Mini-batch gradient accumulation ---

    def zero_grad(self) -> None:
        """Reset accumulated gradients to zero. Call before each mini-batch."""
        import numpy as np
        self._acc_filter_gradients = np.zeros(
            (self.nb_filters, self.input_depth, self.filter_size, self.filter_size),
            dtype=np.float32,
        )
        self._acc_bias_gradient = np.zeros((self.nb_filters,), dtype=np.float32)
        self._acc_count = 0

    def accumulate_grad(self) -> None:
        """Add the current backward() gradients into the accumulators."""
        if not hasattr(self, "_acc_filter_gradients"):
            self.zero_grad()
        self._acc_filter_gradients += self.filter_gradients
        self._acc_bias_gradient += self.bias_gradient
        self._acc_count += 1

    def update_accumulated(self, learning_rate) -> None:
        """Apply averaged accumulated gradients then reset."""
        if not hasattr(self, "_acc_filter_gradients") or self._acc_count == 0:
            return
        n = self._acc_count
        saved_fg, saved_bg = self.filter_gradients, self.bias_gradient
        self.filter_gradients = self._acc_filter_gradients / n
        self.bias_gradient = self._acc_bias_gradient / n
        self.update(learning_rate)
        self.filter_gradients, self.bias_gradient = saved_fg, saved_bg
        self.zero_grad()