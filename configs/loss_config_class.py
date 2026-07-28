import dataclasses 
from typing import List, Dict, Any, Optional

@dataclasses.dataclass
class LossFnConfigs:
    """
    Individual loss fn configs
    """
    loss_type: str
    loss_name: str
    loss_weight: str

    kwargs: Optional[dict[str, Any]] = dataclasses.field(default_factory = dict)


@dataclasses.dataclass
class CompositeLossFnConfigs:
    train_loss_fns: Dict[str, Any] = dataclasses.field(default_factory = lambda: {'Boundary_loss':
        LossFnConfigs(loss_type = 'Boundary_Loss', 
                    loss_name = 'boundary_loss', 
                    loss_weight = 1.0), 
        'Bellman_Loss': LossFnConfigs(loss_type = 'Discounted_Reach_Bellman_Loss', 
                    loss_name = 'bellman_loss', 
                    loss_weight = 1.0,
                    kwargs = {'gamma': 0.993})
    })
    eval_loss_fns: Optional[Dict[str, Any]] = dataclasses.field(default_factory = lambda : {'Eval_Failure_Episode_Metric': LossFnConfigs(loss_type = 'Failure_Episode_Metrics', 
                    loss_name = 'eval_failure_episode_metrics', 
                    loss_weight = 0.), 
                                                                                            
    'Eval_Success_Episode_Metric': LossFnConfigs(loss_type = 'Success_Episode_Metrics', 
                    loss_name = 'eval_success_episode_metrics', 
                    loss_weight = 0.,
                    kwargs = {'sense': 'both'}), 
    'Bellman_Loss': LossFnConfigs(loss_type = 'Discounted_Reach_Bellman_Loss', 
                    loss_name = 'eval_bellman_loss', 
                    loss_weight = 0.,
                    kwargs = {'gamma': 0.993})
    })
    test_loss_fns: Optional[Dict[str, Any]] = dataclasses.field(default_factory = lambda : {'Test_Failure_Episode_Metric': LossFnConfigs(loss_type = 'Failure_Episode_Metrics', 
                    loss_name = 'test_failure_episode_metrics', 
                    loss_weight = 0.), 
                                                                                            
    'Test_Success_Episode_Metric': LossFnConfigs(loss_type = 'Success_Episode_Metrics', 
                    loss_name = 'test_success_episode_metrics', 
                    loss_weight = 0.,
                    kwargs = {'sense': 'both'}), 
    'Bellman_Loss': LossFnConfigs(loss_type = 'Discounted_Reach_Bellman_Loss', 
                    loss_name = 'test_bellman_loss', 
                    loss_weight = 0.,
                    kwargs = {'gamma': 0.993})
    })

    # eval_metrics: Optional[List[str]] = None
    # test_metrics: Optional[List[str]] = None
