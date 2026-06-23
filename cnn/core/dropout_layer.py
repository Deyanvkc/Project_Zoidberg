from random import choices
import copy

class DropoutLayer:
    def __init__(self, dropout_rate):
        self.dropout_rate = float(dropout_rate)
        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0.0, 1.0).")
        self.keep_prob = 1.0 - self.dropout_rate
        self.mask = []
        self.training = True

    def get_config(self) -> dict:
        return {"dropout_rate": self.dropout_rate}

    @classmethod
    def from_config(cls, cfg: dict) -> "DropoutLayer":
        return cls(dropout_rate=cfg["dropout_rate"])

    def set_training(self, training: bool) -> None:
        self.training = bool(training)
        
    def forward(self, input_data):
        self.input_data = []
        self.mask = []
        
        if not self.training or self.dropout_rate == 0.0:
            return copy.deepcopy(input_data)
        
        for i in range(len(input_data)):
            dp_choice = choices([0, 1], weights=[self.keep_prob, self.dropout_rate])
            
            if dp_choice[0] == 1:
                self.input_data.append(0.0)
                self.mask.append(0.0)
            else:
                self.input_data.append(input_data[i] / self.keep_prob)
                self.mask.append(1.0 / self.keep_prob)
                
        return self.input_data
    
    def backward(self, output_gradient):
        if not self.training or self.dropout_rate == 0.0 or not self.mask:
            return copy.deepcopy(output_gradient)
            
        self.input_gradient = []
        
        for value_index in range(len(output_gradient)):
            self.input_gradient.append(output_gradient[value_index] * self.mask[value_index])
        return self.input_gradient
    
    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass