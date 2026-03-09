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

    def train(self, dataset, true_labels, epochs, learning_rate: float = 0.01,
              on_step=None, start_epoch: int = 0, start_step: int = 0):
        """Train the network.

        Args:
            on_step: optional callable invoked after every sample with
                     (epoch, step, total_steps, loss).  When it returns
                     ``True`` the training loop is aborted early.
            start_epoch: epoch index to begin from (for resuming).
            start_step:  step index within the first epoch to begin from
                         (for resuming mid-epoch).  Ignored for epochs
                         after ``start_epoch``.
        """
        self.dataset = dataset
        flowing_data = copy.deepcopy(dataset)
        data_nb = len(flowing_data)

        for i in range(start_epoch, start_epoch + epochs):
            first_step = start_step if i == start_epoch else 0
            for j in range(first_step, data_nb):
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

                if on_step is not None:
                    should_stop = on_step(i, j, data_nb, computed_loss)
                    if should_stop:
                        return
