class FlattenLayer:
    def __init__(self):
        self.input_data = []

    def get_config(self) -> dict:
        return {}

    @classmethod
    def from_config(cls, cfg: dict) -> "FlattenLayer":
        return cls()

    def forward(self, input_data):
        self.input_data = input_data
        
        self.input_depth = len(self.input_data)
        self.input_height = len(self.input_data[0])
        self.input_width = len(self.input_data[0][0])
        
        flatten_values = []
        
        for layer_index in range(self.input_depth):
            for v_index in range(self.input_height):
                for h_index in range(self.input_width):
                    flatten_values.append(self.input_data[layer_index][v_index][h_index])
                    
        return  flatten_values
    
    def backward(self, output_gradient):
        input_gradient = [[[0.0 for ___ in range(self.input_width)] for __ in range(self.input_height)] for i in range(self.input_depth)]
        
        index = 0
        for layer_index in range(self.input_depth):
            for v_index in range(self.input_height):
                for h_index in range(self.input_width):
                    input_gradient[layer_index][v_index][h_index] = output_gradient[index]
                    index += 1

        return input_gradient
    
    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass