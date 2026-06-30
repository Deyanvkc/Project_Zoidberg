class GlobalAveragePoolingLayer:
    def __init__(self):
        self.input_data = []

    def get_config(self) -> dict:
        return {}

    @classmethod
    def from_config(cls, cfg: dict) -> "GlobalAveragePoolingLayer":
        return cls()

    def forward(self, input_data):
        self.input_data = input_data
        self.input_depth = len(input_data)
        self.input_height = len(input_data[0])
        self.input_width = len(input_data[0][0])
        area = self.input_height * self.input_width
        return [
            sum(sum(row) for row in channel) / area
            for channel in input_data
        ]

    def backward(self, output_gradient):
        area = self.input_height * self.input_width
        return [
            [
                [output_gradient[channel_index] / area for _ in range(self.input_width)]
                for __ in range(self.input_height)
            ]
            for channel_index in range(self.input_depth)
        ]

    def update(self, learning_rate):
        pass

    def zero_grad(self) -> None:
        pass

    def accumulate_grad(self) -> None:
        pass

    def update_accumulated(self, learning_rate) -> None:
        pass
