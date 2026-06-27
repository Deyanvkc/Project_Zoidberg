import random
from core.helpers import ProblemType, Helpers

class NeuralNetwork:
    def __init__(self, layers, problem_type: ProblemType):
        self.layers = layers
        self.helpers = Helpers(problem_type)
        
    def predict(self, input_data):        
        for layer in self.layers:
            input_data = layer.forward(input_data)
            
        return self.helpers.activate(logits=input_data)
    
    def train(self, dataset, true_labels, epochs, learning_rate: float = 0.01,
              on_step=None, on_epoch_end=None,
              start_epoch: int = 0, start_step: int = 0,
              batch_size: int = 1, shuffle: bool = True,
              epoch_limit: int | None = None,
              sample_weights=None):
        """Train the network.

        Args:
            on_step: optional callable ``(epoch, step, total_steps, loss) -> bool``.
                     ``step`` is the *sample* index within the epoch (0-based).
                     Return ``True`` to abort training early.
            on_epoch_end: optional callable ``(epoch, mean_loss, learning_rate) -> float``.
                     Return the new learning rate, or ``None`` to stop training.
            start_epoch: epoch index to begin from (for resuming).
            start_step:  sample index within the first epoch to resume from.
            batch_size:  number of samples to accumulate gradients over before
                         applying a weight update.  1 = vanilla SGD (default).
            shuffle:     whether to shuffle sample order at the start of each
                         epoch (except the resume epoch, which keeps its order).
            epoch_limit: if set, only use the first ``epoch_limit`` samples of
                         the (shuffled) pool each epoch, so every epoch trains
                         on a fresh random slice of the full dataset.
            sample_weights: optional per-sample loss/gradient multiplier.
        """
        data_nb = len(dataset)
        if sample_weights is not None and len(sample_weights) != data_nb:
            raise ValueError(
                f"sample_weights length mismatch: {len(sample_weights)} vs {data_nb}"
            )
        effective_epoch_nb = min(epoch_limit, data_nb) if epoch_limit is not None else data_nb
        if effective_epoch_nb <= 0:
            raise ValueError("training dataset is empty; increase train samples or check dataset loading")
        effective_batch = max(1, min(batch_size, effective_epoch_nb))

        for i in range(start_epoch, start_epoch + epochs):
            epoch_loss = 0.0
            steps_counted = 0

            if i == start_epoch:
                first_step = start_step
            else:
                first_step = 0

            all_indices = list(range(data_nb))
            if shuffle:
                random.shuffle(all_indices)
            indices = all_indices[:effective_epoch_nb]

            # Zero accumulators at the start of the first batch
            batch_pos = first_step % effective_batch  # position within current batch
            if batch_pos == 0:
                for layer in self.layers:
                    layer.zero_grad()

            for j in range(first_step, effective_epoch_nb):
                idx = indices[j]
                logits = self.predict(dataset[idx])

                computed_error = self.helpers.compute_error(
                    y_prediction=logits, y_true=true_labels[idx]
                )
                computed_derivative = computed_error["derivative"]
                computed_loss = computed_error["loss"]
                if sample_weights is not None:
                    weight = float(sample_weights[idx])
                    computed_loss *= weight
                    computed_derivative = _scale_gradient(computed_derivative, weight)
                epoch_loss += computed_loss
                steps_counted += 1

                # Backward pass — accumulate gradients, don't apply yet
                for layer in self.layers[::-1]:
                    computed_derivative = layer.backward(computed_derivative)
                    layer.accumulate_grad()

                batch_pos += 1
                is_batch_end = (batch_pos >= effective_batch) or (j == effective_epoch_nb - 1)

                if is_batch_end:
                    for layer in self.layers:
                        layer.update_accumulated(learning_rate)
                    # Ready for next batch
                    batch_pos = 0
                    if j < effective_epoch_nb - 1:  # don't zero after the very last sample
                        for layer in self.layers:
                            layer.zero_grad()

                if on_step is not None:
                    should_stop = on_step(i, j, data_nb, computed_loss)
                    if should_stop:
                        return

            if on_epoch_end is not None:
                mean_loss = epoch_loss / steps_counted if steps_counted > 0 else float("nan")
                result = on_epoch_end(i, mean_loss, learning_rate)
                if result is None:
                    return
                learning_rate = float(result)


def _scale_gradient(gradient, weight: float):
    if isinstance(gradient, list):
        return [_scale_gradient(value, weight) for value in gradient]
    return gradient * weight
