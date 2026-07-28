import dataclasses


@dataclasses.dataclass
class ModelConfigs:
    model_type: str
    num_layers: int
    num_neurons_per_layer: int
    act_fn: str

    input_dim: int
    output_dim: int

    use_layer_norm: bool