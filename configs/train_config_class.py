import dataclasses

@dataclasses.dataclass
class TrainConfigs:
    lr: float
    epoch: int
    batch_size: int

    num_epochs_until_summary: int
    num_epochs_until_ckpt: int
    num_epochs_until_plot: int = 100