import math
from random import uniform

class ConvolutionalLayer:
    def __init__(self, nb_filters, filter_size, input_depth):
        self.input_data = []
        self.nb_filters = nb_filters
        self.filter_size = filter_size
        self.input_depth = input_depth
        self.nb_channel = 0
        
        limit = math.sqrt(6.0 / (input_depth * filter_size * filter_size))
        self.biases = [0.0 for _ in range(self.nb_filters)]
        self.filters = [[[[uniform(-limit, limit) for column in range(self.filter_size)] for row in range(self.filter_size)] for layer in range(self.input_depth)] for filter in range(self.nb_filters)]
        
    def forward(self, input_data):
        self.input_data = input_data
        self.nb_channel = len(input_data)
        input_height = len(input_data[0])
        input_width = len(input_data[0][0])
        
        output_height = input_height - self.filter_size + 1
        output_width = input_width - self.filter_size + 1

        feature_map = [[[0.0 for column in range(output_width)] for row in range(output_height)] for filter in range(self.nb_filters)]
        
        for f_col in range(self.filter_size):
            for h_row in range(self.filter_size):
                for filter_index in range(self.nb_filters):
                    for layer_index in range(self.nb_channel):
                        for row_index in range(output_height):
                            for column_index in range(output_width):
                                dot_product = self.filters[filter_index][layer_index][h_row][f_col] * input_data[layer_index][row_index + h_row][column_index + f_col]
                                feature_map[filter_index][row_index][column_index] += dot_product
        
        for filter_index in range(self.nb_filters):
            for row_index in range(output_height):
                for column_index in range(output_width):
                    feature_map[filter_index][row_index][column_index] += self.biases[filter_index]
                    
        return feature_map
    
    def get_config(self) -> dict:
        return {
            "nb_filters": self.nb_filters,
            "filter_size": self.filter_size,
            "input_depth": self.input_depth,
            "filters": self.filters,
            "biases": self.biases,
        }

    @classmethod
    def from_config(cls, cfg: dict) -> "ConvolutionalLayer":
        layer = cls(
            nb_filters=cfg["nb_filters"],
            filter_size=cfg["filter_size"],
            input_depth=cfg["input_depth"],
        )
        layer.filters = cfg["filters"]
        layer.biases = cfg["biases"]
        return layer

    def backward(self, output_gradient):
        self.bias_gradient = [0.0 for filter in range(self.nb_filters)]

        for filter_index in range(len(output_gradient)):
            for row_index in range(len(output_gradient[filter_index])):
                for column_index in range(len(output_gradient[filter_index][row_index])):
                    self.bias_gradient[filter_index] += output_gradient[filter_index][row_index][column_index]
    
        self.filter_gradients = [[[[0.0 for column in range(self.filter_size)] for row in range(self.filter_size)] for depth in range(self.nb_channel)] for filter in range(self.nb_filters)]
        
        output_gradient_height = len(output_gradient[0])
        output_gradient_width = len(output_gradient[0][0])
        output_gradient_nb = len(output_gradient)
        input_height = len(self.input_data[0])
        input_width = len(self.input_data[0][0])
        output_height = input_height - output_gradient_height + 1
        output_width = input_width - output_gradient_width + 1
        
        for f_col in range(output_gradient_width):
            for h_row in range(output_gradient_height):
                for filter_index in range(output_gradient_nb):
                    for layer_index in range(self.nb_channel):
                        for row_index in range(output_height):
                            for column_index in range(output_width):
                                dot_product = output_gradient[filter_index][h_row][f_col] * self.input_data[layer_index][row_index + h_row][column_index + f_col]
                                self.filter_gradients[filter_index][layer_index][row_index][column_index] += dot_product
                                
        self.input_gradient = [[[0.0 for column in range(input_width)] for row in range(input_height)] for filter in range(self.nb_channel)]
        
        for f_col in range(self.filter_size):
            for h_row in range(self.filter_size):
                for filter_index in range(self.nb_filters):
                    for layer_index in range(self.nb_channel):
                        for row_index in range(output_height):
                            for column_index in range(output_width):
                                dot_product = self.filters[filter_index][layer_index][h_row][f_col] * output_gradient[filter_index][row_index][column_index]
                                self.input_gradient[layer_index][row_index + h_row][column_index + f_col] += dot_product
                                
        return self.input_gradient
    
    
    def update(self, learning_rate):
        for bias_index in range(len(self.biases)):
            self.biases[bias_index] -= learning_rate * self.bias_gradient[bias_index]
            
        for filter_index in range(self.nb_filters):
            for layer_index in range(self.nb_channel):
                for row_index in range(self.filter_size):
                    for column_index in range(self.filter_size):
                        self.filters[filter_index][layer_index][row_index][column_index] -= learning_rate * self.filter_gradients[filter_index][layer_index][row_index][column_index]

    # --- Mini-batch gradient accumulation ---

    def zero_grad(self) -> None:
        """Reset accumulated gradients to zero. Call before each mini-batch."""
        self._acc_filter_gradients = [
            [[[0.0] * self.filter_size for _ in range(self.filter_size)]
             for __ in range(self.input_depth)]
            for ___ in range(self.nb_filters)
        ]
        self._acc_bias_gradient = [0.0] * self.nb_filters
        self._acc_count = 0

    def accumulate_grad(self) -> None:
        """Add the current backward() gradients into the accumulators."""
        if not hasattr(self, "_acc_filter_gradients"):
            self.zero_grad()
        for f in range(self.nb_filters):
            self._acc_bias_gradient[f] += self.bias_gradient[f]
        for f in range(self.nb_filters):
            for d in range(self.nb_channel):
                for r in range(self.filter_size):
                    for c in range(self.filter_size):
                        self._acc_filter_gradients[f][d][r][c] += self.filter_gradients[f][d][r][c]
        self._acc_count += 1

    def update_accumulated(self, learning_rate) -> None:
        """Apply averaged accumulated gradients and reset accumulators."""
        if not hasattr(self, "_acc_filter_gradients") or self._acc_count == 0:
            return
        n = self._acc_count
        for f in range(self.nb_filters):
            self.biases[f] -= learning_rate * self._acc_bias_gradient[f] / n
        for f in range(self.nb_filters):
            for d in range(self.nb_channel):
                for r in range(self.filter_size):
                    for c in range(self.filter_size):
                        self.filters[f][d][r][c] -= learning_rate * self._acc_filter_gradients[f][d][r][c] / n
        self.zero_grad()
                        