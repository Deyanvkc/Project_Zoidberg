class ReLULayer:
    def __init__(self):
        self.input_data = []

    def get_config(self) -> dict:
        return {}

    @classmethod
    def from_config(cls, cfg: dict) -> "ReLULayer":
        return cls()

    @staticmethod
    def _is_3d(data) -> bool:
        # Tenseur 3D = liste de canaux, chaque canal est une liste de lignes.
        return (
            isinstance(data, list)
            and len(data) > 0
            and isinstance(data[0], list)
            and len(data[0]) > 0
            and isinstance(data[0][0], list)
        )

    def forward(self, input_data):
        self.input_data = input_data

        if self._is_3d(input_data):
            # Cas Conv -> ReLU : tenseur (channels, h, w)
            return [
                [[max(0.0, v) for v in row] for row in channel]
                for channel in input_data
            ]

        # Cas FC -> ReLU : vecteur 1D
        return [max(0.0, v) for v in input_data]

    def backward(self, output_gradient):
        if self._is_3d(self.input_data):
            return [
                [
                    [g if x > 0 else 0.0 for g, x in zip(grad_row, in_row)]
                    for grad_row, in_row in zip(grad_channel, in_channel)
                ]
                for grad_channel, in_channel in zip(output_gradient, self.input_data)
            ]

        return [g if x > 0 else 0.0 for g, x in zip(output_gradient, self.input_data)]

    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass
