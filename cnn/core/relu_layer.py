class ReLULayer:
    def __init__(self):
        self.input_data = []
    
    def get_config(self) -> dict:
        return {}

    @classmethod
    def from_config(cls, cfg: dict) -> "ReLULayer":
        return cls()

    def forward(self, input_data):
        self.input_data = input_data
        activated_input = []
        
        for i in input_data:
            activated_input.append(max(0, i))
        
        return activated_input
    
    def backward(self, output_gradient: list):
        input_gradient = []
        index = 0
        
        for o in output_gradient:
            if self.input_data[index] > 0:
                input_gradient.append(o)
            else:
                input_gradient.append(0)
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