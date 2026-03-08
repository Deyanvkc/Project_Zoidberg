import copy

try:
    from .helpers import ProblemType, Helpers
except ImportError:
    from helpers import ProblemType, Helpers


class NeuralNetwork:
    def __init__(self, layers, problem_type: ProblemType):
        self.layers = layers
        self.helpers = Helpers(problem_type)

    def predict(self, input_data):
        for layer in self.layers:
            input_data = layer.forward(input_data)

        return self.helpers.activate(logits=input_data)

    def train(self, dataset, true_labels, epochs, learning_rate: float = 0.01):
        self.dataset = dataset
        flowing_data = copy.deepcopy(dataset)
        data_nb = len(flowing_data)

        for i in range(epochs):
            for j in range(data_nb):
                logits = self.predict(flowing_data[j])

                computed_error = self.helpers.compute_error(
                    y_prediction=logits,
                    y_true=true_labels[j],
                )
                computed_derivative = computed_error["derivative"]
                computed_loss = computed_error["loss"]

                print(f"Loss value at epoch <{i}> is <{computed_loss}>.")

                for layer in self.layers[::-1]:
                    computed_derivative = layer.backward(computed_derivative)
                    layer.update(learning_rate)
