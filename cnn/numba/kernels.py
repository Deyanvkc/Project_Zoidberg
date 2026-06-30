from numba import cuda, float32


@cuda.jit
def conv_forward_kernel(filters, input_data, biases, feature_map):
    col, row = cuda.grid(2)
    filter_index = cuda.blockIdx.z

    if (
        filter_index < feature_map.shape[0]
        and row < feature_map.shape[1]
        and col < feature_map.shape[2]
    ):
        dot_sum = float32(0.0)
        for layer_index in range(input_data.shape[0]):
            for h_row in range(filters.shape[2]):
                for f_col in range(filters.shape[3]):
                    dot_sum += (
                        filters[filter_index, layer_index, h_row, f_col]
                        * input_data[layer_index, row + h_row, col + f_col]
                    )

        feature_map[filter_index, row, col] = dot_sum + biases[filter_index]


@cuda.jit
def conv_bias_gradient_kernel(output_gradient, bias_gradient):
    col, row = cuda.grid(2)
    filter_index = cuda.blockIdx.z

    if (
        filter_index < output_gradient.shape[0]
        and row < output_gradient.shape[1]
        and col < output_gradient.shape[2]
    ):
        cuda.atomic.add(
            bias_gradient,
            filter_index,
            output_gradient[filter_index, row, col],
        )


@cuda.jit
def conv_filter_gradient_kernel(output_gradient, input_data, filter_gradients):
    index = cuda.grid(1)

    filter_count = filter_gradients.shape[0]
    channel_count = filter_gradients.shape[1]
    filter_h = filter_gradients.shape[2]
    filter_w = filter_gradients.shape[3]

    total = filter_count * channel_count * filter_h * filter_w
    if index < total:
        f_col = index % filter_w
        index //= filter_w
        h_row = index % filter_h
        index //= filter_h
        layer_index = index % channel_count
        index //= channel_count
        filter_index = index

        sum_dot = float32(0.0)
        for out_row in range(output_gradient.shape[1]):
            for out_col in range(output_gradient.shape[2]):
                sum_dot += (
                    output_gradient[filter_index, out_row, out_col]
                    * input_data[layer_index, out_row + h_row, out_col + f_col]
                )

        filter_gradients[filter_index, layer_index, h_row, f_col] = sum_dot


@cuda.jit
def conv_input_gradient_kernel(
    filters,
    output_gradient,
    input_gradient,
    output_height,
    output_width,
):
    index = cuda.grid(1)

    filter_count = filters.shape[0]
    channel_count = filters.shape[1]
    filter_h = filters.shape[2]
    filter_w = filters.shape[3]

    total = filter_count * channel_count * filter_h * filter_w * output_height * output_width
    if index < total:
        col_index = index % output_width
        index //= output_width
        row_index = index % output_height
        index //= output_height
        f_col = index % filter_w
        index //= filter_w
        h_row = index % filter_h
        index //= filter_h
        layer_index = index % channel_count
        index //= channel_count
        filter_index = index

        dot_product = (
            filters[filter_index, layer_index, h_row, f_col]
            * output_gradient[filter_index, row_index, col_index]
        )
        cuda.atomic.add(
            input_gradient,
            (layer_index, row_index + h_row, col_index + f_col),
            dot_product,
        )


@cuda.jit
def conv_filter_update_kernel(filters, filter_gradients, learning_rate, nb_channel):
    index = cuda.grid(1)

    filter_count = filters.shape[0]
    filter_h = filters.shape[2]
    filter_w = filters.shape[3]

    total = filter_count * nb_channel * filter_h * filter_w
    if index < total:
        col = index % filter_w
        index //= filter_w
        row = index % filter_h
        index //= filter_h
        layer = index % nb_channel
        index //= nb_channel
        filter_index = index

        filters[filter_index, layer, row, col] -= (
            learning_rate * filter_gradients[filter_index, layer, row, col]
        )


@cuda.jit
def vector_update_kernel(values, gradients, learning_rate):
    index = cuda.grid(1)
    if index < values.size:
        values[index] -= learning_rate * gradients[index]


@cuda.jit
def fc_forward_kernel(weights, biases, input_data, output_data):
    output_index = cuda.grid(1)
    if output_index < output_data.size:
        sum_dot = float32(0.0)
        for input_index in range(input_data.size):
            sum_dot += input_data[input_index] * weights[input_index, output_index]
        output_data[output_index] = sum_dot + biases[output_index]


@cuda.jit
def fc_weight_gradient_kernel(input_data, output_gradient, weight_gradient):
    input_index, output_index = cuda.grid(2)

    if input_index < weight_gradient.shape[0] and output_index < weight_gradient.shape[1]:
        weight_gradient[input_index, output_index] = (
            input_data[input_index] * output_gradient[output_index]
        )


@cuda.jit
def fc_input_gradient_kernel(weights, output_gradient, input_gradient):
    input_index = cuda.grid(1)

    if input_index < input_gradient.size:
        sum_dot = float32(0.0)
        for output_index in range(output_gradient.size):
            sum_dot += weights[input_index, output_index] * output_gradient[output_index]
        input_gradient[input_index] = sum_dot


@cuda.jit
def fc_weight_update_kernel(weights, weight_gradient, learning_rate):
    input_index, output_index = cuda.grid(2)

    if input_index < weights.shape[0] and output_index < weights.shape[1]:
        weights[input_index, output_index] -= (
            learning_rate * weight_gradient[input_index, output_index]
        )


@cuda.jit
def relu_forward_kernel(input_data, activated_input):
    index = cuda.grid(1)
    if index < input_data.size:
        value = input_data[index]
        activated_input[index] = value if value > float32(0.0) else float32(0.0)


@cuda.jit
def relu_backward_kernel(input_data, output_gradient, input_gradient):
    index = cuda.grid(1)
    if index < output_gradient.size:
        if input_data[index] > float32(0.0):
            input_gradient[index] = output_gradient[index]
        else:
            input_gradient[index] = float32(0.0)


@cuda.jit
def flatten_forward_kernel(input_data, flatten_values):
    index = cuda.grid(1)
    if index < flatten_values.size:
        width = input_data.shape[2]
        height = input_data.shape[1]

        h_index = index % width
        tmp = index // width
        v_index = tmp % height
        layer_index = tmp // height

        flatten_values[index] = input_data[layer_index, v_index, h_index]


@cuda.jit
def flatten_backward_kernel(output_gradient, input_gradient):
    index = cuda.grid(1)
    total = input_gradient.shape[0] * input_gradient.shape[1] * input_gradient.shape[2]

    if index < total:
        width = input_gradient.shape[2]
        height = input_gradient.shape[1]

        h_index = index % width
        tmp = index // width
        v_index = tmp % height
        layer_index = tmp // height

        input_gradient[layer_index, v_index, h_index] = output_gradient[index]


@cuda.jit
def max_pool_forward_kernel(input_data, pooling_feature_maps, max_value_map, pool_size, stride):
    h_index, v_index = cuda.grid(2)
    feature_map_index = cuda.blockIdx.z

    if (
        feature_map_index < pooling_feature_maps.shape[0]
        and v_index < pooling_feature_maps.shape[1]
        and h_index < pooling_feature_maps.shape[2]
    ):
        start_y = stride * v_index
        start_x = stride * h_index

        max_value = input_data[feature_map_index, start_y, start_x]
        max_x = start_x
        max_y = start_y

        for y in range(pool_size):
            for x in range(pool_size):
                candidate = input_data[feature_map_index, start_y + y, start_x + x]
                if candidate > max_value:
                    max_value = candidate
                    max_x = start_x + x
                    max_y = start_y + y

        pooling_feature_maps[feature_map_index, v_index, h_index] = max_value
        max_value_map[feature_map_index, v_index, h_index, 0] = feature_map_index
        max_value_map[feature_map_index, v_index, h_index, 1] = max_x
        max_value_map[feature_map_index, v_index, h_index, 2] = max_y


@cuda.jit
def avg_pool_forward_kernel(input_data, pooling_feature_maps, pool_size, stride):
    h_index, v_index = cuda.grid(2)
    feature_map_index = cuda.blockIdx.z

    if (
        feature_map_index < pooling_feature_maps.shape[0]
        and v_index < pooling_feature_maps.shape[1]
        and h_index < pooling_feature_maps.shape[2]
    ):
        start_y = stride * v_index
        start_x = stride * h_index

        sum_value = float32(0.0)
        for y in range(pool_size):
            for x in range(pool_size):
                sum_value += input_data[feature_map_index, start_y + y, start_x + x]

        pooling_feature_maps[feature_map_index, v_index, h_index] = sum_value / (pool_size * pool_size)


@cuda.jit
def max_pool_backward_kernel(output_gradient, max_value_map, input_gradient):
    h_index, v_index = cuda.grid(2)
    feature_map_index = cuda.blockIdx.z

    if (
        feature_map_index < output_gradient.shape[0]
        and v_index < output_gradient.shape[1]
        and h_index < output_gradient.shape[2]
    ):
        max_value_index = max_value_map[feature_map_index, v_index, h_index, 0]
        max_value_x = max_value_map[feature_map_index, v_index, h_index, 1]
        max_value_y = max_value_map[feature_map_index, v_index, h_index, 2]

        cuda.atomic.add(
            input_gradient,
            (max_value_index, max_value_y, max_value_x),
            output_gradient[feature_map_index, v_index, h_index],
        )


@cuda.jit
def avg_pool_backward_kernel(output_gradient, input_gradient, pool_size, stride):
    index = cuda.grid(1)

    error_value_nb = output_gradient.shape[0]
    error_value_height = output_gradient.shape[1]
    error_value_width = output_gradient.shape[2]

    total = error_value_nb * error_value_height * error_value_width * pool_size * pool_size
    if index < total:
        px = index % pool_size
        index //= pool_size
        py = index % pool_size
        index //= pool_size
        h_index = index % error_value_width
        index //= error_value_width
        v_index = index % error_value_height
        index //= error_value_height
        error_value_index = index

        shared_error = (
            output_gradient[error_value_index, v_index, h_index]
            / (pool_size * pool_size)
        )

        input_y = stride * v_index + py
        input_x = stride * h_index + px

        cuda.atomic.add(
            input_gradient,
            (error_value_index, input_y, input_x),
            shared_error,
        )
