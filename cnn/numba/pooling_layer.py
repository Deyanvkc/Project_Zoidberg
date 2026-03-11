import copy

import numpy as np
from numba import cuda

try:
    from .kernels import (
        avg_pool_backward_kernel,
        avg_pool_forward_kernel,
        max_pool_backward_kernel,
        max_pool_forward_kernel,
    )
except ImportError:
    from kernels import (
        avg_pool_backward_kernel,
        avg_pool_forward_kernel,
        max_pool_backward_kernel,
        max_pool_forward_kernel,
    )


class PoolingLayer:
    # pooling_mode: string = "max" or "avg"

    def __init__(self, pool_size, stride, pooling_mode, padding):
        self.pool_size = pool_size
        self.stride = stride
        self.pooling_mode = pooling_mode
        self.padding = padding

        self.pooling_window = [[i for i in range(self.pool_size)] for i in range(self.pool_size)]

    def get_config(self) -> dict:
        return {
            "pool_size": self.pool_size,
            "stride": self.stride,
            "pooling_mode": self.pooling_mode,
            "padding": bool(self.padding),
        }

    @classmethod
    def from_config(cls, cfg: dict) -> "PoolingLayer":
        return cls(
            pool_size=cfg["pool_size"],
            stride=cfg["stride"],
            pooling_mode=cfg["pooling_mode"],
            padding=cfg["padding"],
        )

    def forward(self, input_data):
        self.input_data = np.asarray(copy.deepcopy(input_data), dtype=np.float32)

        feature_map_nb = self.input_data.shape[0]
        feature_map_height = self.input_data.shape[1]
        feature_map_width = self.input_data.shape[2]

        if self.padding:
            new_input_data = np.zeros(
                (feature_map_nb, feature_map_height + 2, feature_map_width + 2),
                dtype=np.float32,
            )
            new_input_data[:, 1:-1, 1:-1] = self.input_data
            self.input_data = new_input_data
            feature_map_height = self.input_data.shape[1]
            feature_map_width = self.input_data.shape[2]

        output_size = (feature_map_width - self.pool_size) // self.stride + 1

        pooling_feature_maps = np.zeros(
            (feature_map_nb, output_size, output_size),
            dtype=np.float32,
        )
        self.max_value_map = np.zeros(
            (feature_map_nb, output_size, output_size, 3),
            dtype=np.int32,
        )

        threads_per_block = (16, 16, 1)
        blocks_per_grid = (
            (output_size + threads_per_block[0] - 1) // threads_per_block[0],
            (output_size + threads_per_block[1] - 1) // threads_per_block[1],
            feature_map_nb,
        )

        d_input_data = cuda.to_device(self.input_data)
        d_pooling_feature_maps = cuda.to_device(pooling_feature_maps)

        if self.pooling_mode == "max":
            d_max_value_map = cuda.to_device(self.max_value_map)
            max_pool_forward_kernel[blocks_per_grid, threads_per_block](
                d_input_data,
                d_pooling_feature_maps,
                d_max_value_map,
                self.pool_size,
                self.stride,
            )
            self.max_value_map = d_max_value_map.copy_to_host()
        else:
            avg_pool_forward_kernel[blocks_per_grid, threads_per_block](
                d_input_data,
                d_pooling_feature_maps,
                self.pool_size,
                self.stride,
            )

        return d_pooling_feature_maps.copy_to_host()

    def backward(self, output_gradient):
        output_gradient = np.asarray(output_gradient, dtype=np.float32)

        error_value_nb = output_gradient.shape[0]
        error_value_height = output_gradient.shape[1]
        error_value_width = output_gradient.shape[2]

        input_depth = self.input_data.shape[0]
        input_height = self.input_data.shape[1]
        input_width = self.input_data.shape[2]

        input_gradient = np.zeros(
            (input_depth, input_height, input_width),
            dtype=np.float32,
        )

        d_output_gradient = cuda.to_device(output_gradient)
        d_input_gradient = cuda.to_device(input_gradient)

        if self.pooling_mode == "max":
            d_max_value_map = cuda.to_device(self.max_value_map)

            threads_per_block_2d = (16, 16, 1)
            blocks_per_grid_2d = (
                (error_value_width + threads_per_block_2d[0] - 1) // threads_per_block_2d[0],
                (error_value_height + threads_per_block_2d[1] - 1) // threads_per_block_2d[1],
                error_value_nb,
            )

            max_pool_backward_kernel[blocks_per_grid_2d, threads_per_block_2d](
                d_output_gradient,
                d_max_value_map,
                d_input_gradient,
            )
        else:
            total = (
                error_value_nb
                * error_value_height
                * error_value_width
                * self.pool_size
                * self.pool_size
            )
            threads_per_block_1d = 256
            blocks_per_grid_1d = (total + threads_per_block_1d - 1) // threads_per_block_1d

            avg_pool_backward_kernel[blocks_per_grid_1d, threads_per_block_1d](
                d_output_gradient,
                d_input_gradient,
                self.pool_size,
                self.stride,
            )

        input_gradient = d_input_gradient.copy_to_host()

        if self.padding:
            input_gradient = input_gradient[:, 1:-1, 1:-1]

        return input_gradient

    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass