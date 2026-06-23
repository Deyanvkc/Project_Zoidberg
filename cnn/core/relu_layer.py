class ReLULayer:
    def __init__(self):
        self.input_data = []
    
    def get_config(self) -> dict:
        return {}

    @classmethod
    def from_config(cls, cfg: dict) -> "ReLULayer":
        return cls()

    def _relu_recursive(self, value):
        if isinstance(value, list):
            return [self._relu_recursive(v) for v in value]
        return value if value > 0 else 0.0

    def _relu_grad_recursive(self, input_value, output_grad):
        if isinstance(input_value, list):
            return [
                self._relu_grad_recursive(in_v, grad_v)
                for in_v, grad_v in zip(input_value, output_grad)
            ]
        return output_grad if input_value > 0 else 0.0

    def forward(self, input_data):
        self.input_data = input_data
        return self._relu_recursive(input_data)
    
    def backward(self, output_gradient: list):
        return self._relu_grad_recursive(self.input_data, output_gradient)
    
    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass