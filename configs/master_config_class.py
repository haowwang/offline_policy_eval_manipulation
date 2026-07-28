import dataclasses
from configs.model_config_class import ModelConfigs
from configs.train_config_class import TrainConfigs
from configs.experiment_config_class import ExperimentConfigs
from configs.dataset_config_class import DatasetConfigs
from configs.loss_config_class import CompositeLossFnConfigs



@dataclasses.dataclass
class Args:
    model_configs: ModelConfigs = dataclasses.field(default_factory = ModelConfigs)
    train_configs: TrainConfigs = dataclasses.field(default_factory = TrainConfigs)
    experiment_configs: ExperimentConfigs = dataclasses.field(default_factory = ExperimentConfigs)
    dataset_configs: DatasetConfigs = dataclasses.field(default_factory = DatasetConfigs)
    loss_fn_configs: CompositeLossFnConfigs = dataclasses.field(default_factory = CompositeLossFnConfigs)
