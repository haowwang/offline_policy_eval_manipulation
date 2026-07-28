import dataclasses
from typing import Optional, List, Dict, Any

@dataclasses.dataclass
class DatasetConfigs:
    dataset_type: str

    train_dataset_path_list: List[str]
    input_processing: bool = False
    proprio_dim: int = 0

    num_requested_episodes: Optional[int] = None

    train_traj_exclusion_list: Optional[List[int]] = dataclasses.field(default_factory=list)
    eval_traj_exclusion_list: Optional[List[int]] = dataclasses.field(default_factory=list)
    test_traj_exclusion_list: Optional[List[int]] = dataclasses.field(default_factory=list)
    eval_dataset_path_list: Optional[List[str]] = None
    test_dataset_path_list: Optional[List[str]] = None

    train_traj_truncation_arr_path: Optional[str] = None
    test_traj_truncation_arr_path: Optional[str] = None

    method_specific_params: Optional[Dict[str, Any]] = dataclasses.field(default_factory = dict)

    # configs for replay buffer
    use_per: bool = False
    replay_buffer_capacity: int = 10000
    num_per_grad_steps: int = -1
    alpha: float = 0.1
    beta_start: float = 0.4
    beta_end: float = 1.0
    

    def __post_init__(self):
        if self.eval_dataset_path_list is None:
            self.eval_dataset_path_list = self.train_dataset_path_list
        if self.test_dataset_path_list is None:
            self.test_dataset_path_list = self.train_dataset_path_list