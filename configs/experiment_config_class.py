import dataclasses
from typing import Optional

@dataclasses.dataclass
class ExperimentConfigs:
    experiment_name: str
    experiment_mode: str
    experiment_effective_horizon: int
    
    method_name: str

    saving_base_dir: str
    saving_dir: str

    device: str

    wandb_entity: str
    wandb_project: str
    wandb_group: str
    wandb_experiment_note: str

    seed: int

    num_eval_plots:Optional[int] = None
    num_test_plots: Optional[int] = None

    experiment_max_horizon: Optional[int] = None