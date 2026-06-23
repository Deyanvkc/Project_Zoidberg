import random

from numba import cuda

try:
    from .helpers import ProblemType, Helpers
except ImportError:
    from helpers import ProblemType, Helpers


def _flush_cuda_deallocations() -> None:
    """Eagerly free pending CUDA allocations while the context is still live.

    Every cuda.to_device() call inside forward/backward/update leaves a
    deferred cuMemFree in the weakref finalizer queue.  If the CUDA context
    dies before Python's GC drains that queue the finalizer raises
    CudaAPIError [700].  Calling this after each batch drains the queue
    synchronously and keeps VRAM usage bounded.
    """
    try:
        ctx = cuda.current_context()
        ctx.deallocations.clear()
    except Exception:
        pass  # no active context — nothing to do


class NeuralNetwork:
    def __init__(self, layers, problem_type: ProblemType):
        self.layers = layers
        self.helpers = Helpers(problem_type)

    def _forward(self, input_data, *, training: bool):
        for layer in self.layers:
            if hasattr(layer, "set_training"):
                layer.set_training(training)
            input_data = layer.forward(input_data)
        return input_data

    def predict(self, input_data):
        logits = self._forward(input_data, training=False)
        return self.helpers.activate(logits=logits)

    def train(self, dataset, true_labels, epochs, learning_rate: float = 0.01,
              on_step=None, on_epoch_end=None,
              start_epoch: int = 0, start_step: int = 0,
              batch_size: int = 1, shuffle: bool = True,
              epoch_limit: int | None = None):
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
                         the (shuffled) pool each epoch.
        """
        data_nb = len(dataset)
        effective_epoch_nb = min(epoch_limit, data_nb) if epoch_limit is not None else data_nb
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

            batch_pos = first_step % effective_batch
            if batch_pos == 0:
                for layer in self.layers:
                    layer.zero_grad()

            for j in range(first_step, effective_epoch_nb):
                idx = indices[j]
                logits = self._forward(dataset[idx], training=True)
                logits = self.helpers.activate(logits=logits)

                computed_error = self.helpers.compute_error(
                    y_prediction=logits,
                    y_true=true_labels[idx],
                )
                computed_derivative = computed_error["derivative"]
                computed_loss = computed_error["loss"]
                epoch_loss += computed_loss
                steps_counted += 1

                for layer in self.layers[::-1]:
                    computed_derivative = layer.backward(computed_derivative)
                    layer.accumulate_grad()

                batch_pos += 1
                is_batch_end = (batch_pos >= effective_batch) or (j == effective_epoch_nb - 1)

                if is_batch_end:
                    for layer in self.layers:
                        layer.update_accumulated(learning_rate)
                    _flush_cuda_deallocations()
                    batch_pos = 0
                    if j < effective_epoch_nb - 1:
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
