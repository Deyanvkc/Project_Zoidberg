import copy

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
        self.input_data = copy.deepcopy(input_data)
        feature_map_nb = len(self.input_data)
        feature_map_height = len(self.input_data[0])
        feature_map_width = len(self.input_data[0][0])
        
        # Apply padding if "padding" = true
        if self.padding:
            new_input_data = [[[0.0 for column in range(feature_map_width + 2)] for row in range(feature_map_height + 2)] for feature_map in range(feature_map_nb)]
            
            for feature_map_index in range(feature_map_nb):
                for row_index in range(feature_map_height):
                    for column_index in range(feature_map_width):
                        new_input_data[feature_map_index][row_index + 1][column_index + 1] = self.input_data[feature_map_index][row_index][column_index]
            
            feature_map_nb = len(new_input_data)
            feature_map_height = len(new_input_data[0])
            feature_map_width = len(new_input_data[0][0])
            
            self.input_data = new_input_data
        
        output_size = (feature_map_width - self.pool_size) // self.stride + 1
        
        pooling_feature_maps = [[[0.0 for ___ in range(output_size)] for __ in range(output_size)] for _ in range(feature_map_nb)]
        self.max_value_map = [[[0.0 for ___ in range(output_size)] for __ in range(output_size)] for _ in range(feature_map_nb)]
        
        for feature_map_index in range(feature_map_nb):
            for v_index in range(output_size):
                for h_index in range(output_size):
                    batch = []
                    for y in range(self.pool_size):
                        for x in range(self.pool_size):
                            batch.append(self.input_data[feature_map_index][self.stride * v_index + y][self.stride * h_index + x])
                    if self.pooling_mode == "max":
                        max_value = max(batch)
                        max_value_x = self.stride * h_index + batch.index(max_value) % self.pool_size
                        max_value_y = self.stride * v_index + int(batch.index(max_value) / self.pool_size)
                        
                        pooling_feature_maps[feature_map_index][v_index][h_index] = max_value
                        self.max_value_map[feature_map_index][v_index][h_index] = (feature_map_index, max_value_x, max_value_y)
                    else:
                        pooling_feature_maps[feature_map_index][v_index][h_index] = sum(batch) / len(batch)

        return pooling_feature_maps
    
    def backward(self, output_gradient):
        error_value_nb = len(output_gradient)
        error_value_height = len(output_gradient[0])
        error_value_width = len(output_gradient[0][0])
        
        input_depth = len(self.input_data)
        input_height = len(self.input_data[0])
        input_width = len(self.input_data[0][0])

        input_gradient = [[[0.0 for ___ in range(input_width)] for __ in range(input_height)] for _ in range(input_depth)]
        
        for error_value_index in range(error_value_nb):
            for v_index in range(error_value_height):
                for h_index in range(error_value_width):
                    if self.pooling_mode == "max":
                        max_value_index = self.max_value_map[error_value_index][v_index][h_index][0]
                        max_value_x = self.max_value_map[error_value_index][v_index][h_index][1]
                        max_value_y = self.max_value_map[error_value_index][v_index][h_index][2]
                        
                        input_gradient[max_value_index][max_value_y][max_value_x] += output_gradient[error_value_index][v_index][h_index]
                    else:
                        shared_error = output_gradient[error_value_index][v_index][h_index] / (self.pool_size * self.pool_size)
                        
                        for i in range(self.pool_size):
                            for j in range(self.pool_size):
                                input_gradient[error_value_index][self.stride * v_index + i][self.stride * h_index + j] += shared_error
        
        
        if self.padding:
            # Strip the 1-pixel zero border that was added in forward().
            # input_gradient has padded dimensions; slice back to original size.
            unpadded = [[[0.0 for ___ in range(input_width - 2)] for __ in range(input_height - 2)] for _ in range(input_depth)]
            for layer_index in range(input_depth):
                for r in range(input_height - 2):
                    for c in range(input_width - 2):
                        unpadded[layer_index][r][c] = input_gradient[layer_index][r + 1][c + 1]
            input_gradient = unpadded
            
        return input_gradient
    
    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass