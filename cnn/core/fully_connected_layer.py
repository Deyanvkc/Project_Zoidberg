import math
from random import uniform

class FullyConnectedLayer:
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size
        self.input_data = []
        
        limit = math.sqrt(6.0 / input_size)
        self.weights = [[uniform(-limit, limit) for __ in range(output_size)] for _ in range(input_size)]
        self.biases = [0.0 for _ in range(output_size)]
        
    def forward(self, input_data):
        result = []
        
        for j in range(self.output_size):
            sum_dot_product = 0
            for i in range(self.input_size):
                dot_product = input_data[i]*self.weights[i][j]
                sum_dot_product += dot_product
            result.append(sum_dot_product+self.biases[j])
        self.input_data = input_data
        
        return result
    
    def backward(self, output_gradient):
        self.bias_gradient = output_gradient
        self.weight_gradient = [[0.0 for __ in range(self.output_size)] for _ in range(self.input_size)]
        self.input_gradient = []
        
        for j in range(self.input_size):
            for i in range(self.output_size):
                self.weight_gradient[j][i] = self.input_data[j] * output_gradient[i]
        for j in range(self.input_size):
            sum_dot_product = 0
            for i in range(self.output_size):
                dot_product = self.weights[j][i] * output_gradient[i]
                sum_dot_product += dot_product
            self.input_gradient.append(sum_dot_product)
            
        return self.input_gradient
    
    def update(self, learning_rate):
        for bias_index in range(len(self.biases)):
            self.biases[bias_index] -= learning_rate * self.bias_gradient[bias_index]
            
        for input_index in range(self.input_size):
            for output_index in range(self.output_size):
                self.weights[input_index][output_index] -= learning_rate * self.weight_gradient[input_index][output_index]