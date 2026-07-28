import torch 
from abc import abstractmethod
from typing_extensions import override
import utils
import utils.computation_utils

LOSS_FN_REGISTRY = {}

def register_loss_fn(loss_fn_name):
    def decorator(cls):
        LOSS_FN_REGISTRY[loss_fn_name] = cls
        return cls
    return decorator


class LossFn():
    def __init__(self, name, loss_weight):
        self.name = name
        self.loss_weight = loss_weight
    
    @abstractmethod
    def compute_loss(self, **kwargs):
        pass


@register_loss_fn(loss_fn_name='Discounted_Reach_Bellman_Loss')
class DiscountedReachBellmanLoss(LossFn):
    def __init__(self, gamma: float, loss_weight: float, loss_criteria: str = 'l2', name = 'Discounted_Reach_Bellman_Loss', **kwargs):
        super().__init__(name = name, loss_weight = loss_weight)
        self.gamma = gamma
        self.loss_criteria = loss_criteria

    @override
    def compute_loss(self, *, v_x, v_x_next, l_x, bellman_loss_excl_mask = None, loss_fn_method_name: str, use_per: bool = False, **kwargs):
        assert isinstance(l_x, torch.Tensor), 'lx is not a torch tensor'

        bellman_target = utils.computation_utils.compute_bellman_update_target(v_x_next = v_x_next, l_x = l_x, bellman_gamma = self.gamma, method_name = loss_fn_method_name)
        if bellman_loss_excl_mask is not None:
            bellman_target[bellman_loss_excl_mask] = v_x[bellman_loss_excl_mask]

        if self.loss_criteria == 'l2':
            loss_reduction_fn = torch.nn.MSELoss(reduction = 'mean')
        elif self.loss_criteria == 'l1':
            loss_reduction_fn = torch.nn.L1Loss(reduction = 'mean')
        else:
            raise NotImplemented('Loss criteria {:s} is not implemented'.format(self.loss_criteria))

        reduced_loss = loss_reduction_fn(v_x, bellman_target)

        # Only compute unreduced loss when using PER
        if use_per:
            if self.loss_criteria == 'l2':
                unreduced_loss_reduction_fn = torch.nn.MSELoss(reduction = 'none')
            elif self.loss_criteria == 'l1':
                unreduced_loss_reduction_fn = torch.nn.L1Loss(reduction = 'none')
            unreduced_loss = unreduced_loss_reduction_fn(v_x, bellman_target)
            return {'reduced_loss': reduced_loss, 'unreduced_loss': unreduced_loss}
        else:
            return reduced_loss
    

@register_loss_fn(loss_fn_name='Discounted_Reach_Bellman_Pass_Through_Loss')
class DiscountedReachBellmanPassThroughLoss(LossFn):
    def __init__(self, gamma: float, loss_weight: float, loss_criteria: str = 'l2', name = 'Discounted_Reach_Bellman_Pass_Through_Loss', **kwargs):
        super().__init__(name = name, loss_weight = loss_weight)
        self.gamma = gamma
        self.loss_criteria = loss_criteria

    @override
    def compute_loss(self, *, v_x, v_x_next, l_x, bellman_loss_excl_mask = None, loss_fn_method_name: str, use_per: bool = False, **kwargs):
        assert isinstance(l_x, torch.Tensor), 'lx is not a torch tensor'

        bellman_target = utils.computation_utils.compute_bellman_update_target(v_x_next = v_x_next, l_x = l_x, bellman_gamma = self.gamma, method_name = loss_fn_method_name)
        if bellman_loss_excl_mask is not None:
            bellman_target[bellman_loss_excl_mask] = v_x[bellman_loss_excl_mask]

        if self.loss_criteria == 'l2':
            loss_reduction_fn = torch.nn.MSELoss(reduction = 'mean')
        elif self.loss_criteria == 'l1':
            loss_reduction_fn = torch.nn.L1Loss(reduction = 'mean')
        else:
            raise NotImplemented('Loss criteria {:s} is not implemented'.format(self.loss_criteria))

        reduced_loss = loss_reduction_fn(v_x, bellman_target)

        # Only compute unreduced loss when using PER
        if use_per:
            # compute the unreduced loss (a nx1 tensor instead of a scalar tensor)
            unreduced_loss_reduction_fn = torch.nn.L1Loss(reduction = 'none')
            unreduced_loss = unreduced_loss_reduction_fn(v_x, bellman_target)
            return {'reduced_loss': reduced_loss, 'unreduced_loss': unreduced_loss}
        else:
            return reduced_loss
    

@register_loss_fn(loss_fn_name = 'Discounted_Bellman_Loss')
class DiscountedBellmanLoss(LossFn):
    def __init__(self, gamma: float, loss_weight: float, loss_criteria: str = 'l2', name = 'Discounted_Bellman_Loss', **kwargs):
        super().__init__(name = name, loss_weight = loss_weight)
        self.gamma = gamma
        self.loss_criteria = loss_criteria

    @override
    def compute_loss(self, v_x, v_x_next, l_x, bellman_loss_excl_mask = None, use_per: bool = False, **kwargs):
        bellman_target = l_x + self.gamma * v_x_next
        if bellman_loss_excl_mask is not None:
            bellman_target[bellman_loss_excl_mask] = v_x[bellman_loss_excl_mask]

        if self.loss_criteria == 'l2':
            loss_reduction_fn = torch.nn.MSELoss(reduction = 'mean')
        elif self.loss_criteria == 'l1':
            loss_reduction_fn = torch.nn.L1Loss(reduction = 'mean')
        else:
            raise NotImplemented('Loss criteria {:s} is not implemented'.format(self.loss_criteria))

        reduced_loss = loss_reduction_fn(v_x, bellman_target)

        # Only compute unreduced loss when using PER
        if use_per:
            if self.loss_criteria == 'l2':
                unreduced_loss_reduction_fn = torch.nn.MSELoss(reduction = 'none')
            elif self.loss_criteria == 'l1':
                unreduced_loss_reduction_fn = torch.nn.L1Loss(reduction = 'none')
            unreduced_loss = unreduced_loss_reduction_fn(v_x, bellman_target)
            return {'reduced_loss': reduced_loss, 'unreduced_loss': unreduced_loss}
        else:
            return reduced_loss
    

@register_loss_fn(loss_fn_name = 'Boundary_Loss')
class BoundaryLoss(LossFn):
    def __init__(self, loss_weight, loss_criteria: str = 'l2', name = 'Boundary_Loss', **kwargs):
        self.loss_criteria = loss_criteria
        super().__init__(name = name, loss_weight = loss_weight)

    @override
    def compute_loss(self, v_x, l_x, boundary_mask, **kwargs):
        
        diff = v_x - l_x
        diff[~boundary_mask] = 0. # do not look at states not on the boundary 

        if self.loss_criteria == 'l2':
            loss = torch.mean(diff ** 2)
        elif self.loss_criteria == 'l1':
            loss = torch.mean(torch.abs(diff))
        else:
            raise NotImplemented('Loss criteria {:s} is not implemented'.format(self.loss_criteria))
        
        return loss


@register_loss_fn(loss_fn_name = 'Regression_Loss')
class RegressionLoss(LossFn):
    def __init__(self, loss_weight, loss_criteria: str = 'l2', name = 'Regression_Loss', **kwargs):
        super().__init__(name = name, loss_weight = loss_weight)
        self.loss_criteria = loss_criteria

    @override
    def compute_loss(self, regression_loss_output, regression_loss_target, use_per: bool = False, **kwargs):
        diff = regression_loss_output - regression_loss_target

        if self.loss_criteria == 'l2':
            reduced_loss = torch.mean(diff ** 2)
        elif self.loss_criteria == 'l1':
            reduced_loss = torch.mean(torch.abs(diff))
        else:
            raise NotImplemented('Loss criteria {:s} is not implemented'.format(self.loss_criteria))

        # Only compute unreduced loss when using PER
        if use_per:
            if self.loss_criteria == 'l2':
                unreduced_loss = diff ** 2
            elif self.loss_criteria == 'l1':
                unreduced_loss = torch.abs(diff)
            return {'reduced_loss': reduced_loss, 'unreduced_loss': unreduced_loss}
        else:
            return reduced_loss
    

@register_loss_fn(loss_fn_name = 'BCE_Loss')
class BCELoss(LossFn):
    def __init__(self, loss_weight, loss_criteria: str = None, name = 'BCE_Loss', **kwargs):
        super().__init__(name = name, loss_weight = loss_weight)
        self.loss_criteria = loss_criteria

    @override
    def compute_loss(self, classification_loss_output, classification_loss_target, use_per: bool = False, **kwargs):
        reduced_loss_fn = torch.nn.BCEWithLogitsLoss(reduction='mean')
        reduced_loss = reduced_loss_fn(classification_loss_output, classification_loss_target)

        # Only compute unreduced loss when using PER
        if use_per:
            unreduced_loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none')
            unreduced_loss = unreduced_loss_fn(classification_loss_output, classification_loss_target)
            return {'reduced_loss': reduced_loss, 'unreduced_loss': unreduced_loss}
        else:
            return reduced_loss
    

@register_loss_fn(loss_fn_name = 'CE_Loss')
class CrossEntropyLoss(LossFn):
    def __init__(self, loss_weight, loss_criteria: str = None, name = 'CE_Loss', **kwargs):
        super().__init__(name = name, loss_weight = loss_weight)
        self.loss_criteria = loss_criteria

    @override
    def compute_loss(self, ce_loss_output, ce_loss_target, use_per: bool = False, **kwargs):
        reduced_loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')

        # Ensure target is 1D tensor of class indices
        if ce_loss_target.dim() > 1:
            ce_loss_target = ce_loss_target.squeeze(-1)

        reduced_loss = reduced_loss_fn(ce_loss_output, ce_loss_target.long())

        # Only compute unreduced loss when using PER
        if use_per:
            unreduced_loss_fn = torch.nn.CrossEntropyLoss(reduction='none')
            unreduced_loss = unreduced_loss_fn(ce_loss_output, ce_loss_target.long())
            return {'reduced_loss': reduced_loss, 'unreduced_loss': unreduced_loss}
        else:
            return reduced_loss
    

@register_loss_fn(loss_fn_name='Success_Episode_Metrics')
class SuccessEpisodeMetrics(LossFn):
    def __init__(self, effective_horizon:int, loss_weight: float = 0., name: str = 'Success_Episode_Metrics', loss_criteria: str = 'l1' , **kwargs):
        super().__init__(name = name, loss_weight = loss_weight)
        assert loss_criteria in ['l1'], 'SuccessEpisodeEvalMetrics loss metric *{:s}* is not implemented'.format(loss_criteria)
        self.loss_criteria = loss_criteria
        
        assert effective_horizon > 1, 'Experiment effective horizon cannot be less than 1'
        self.effective_horizon = effective_horizon

    @override
    def compute_loss(self, success_episode_metrics_inputs:torch.Tensor, success_episode_metrics_status: bool, loss_fn_method_name: str, bellman_gamma: float = None, reward_normalization_constant: int = None, success_episode_metrics_truncation_start_idx: int = None, **kwargs):
        if loss_fn_method_name in ['value_iteration_baseline', 'mc_baseline', 'mc_dist_baseline']:
            assert reward_normalization_constant is not None, 'reward normalization constant is missing for *{:s}* in SuccessEpisodeMetrics computation'.format(loss_fn_method_name)
        elif loss_fn_method_name == 'basic_classification':
            assert 'logit_conversion_threshold' in kwargs and kwargs['logit_conversion_threshold'] >= 0., f'Logit conversion threshold missing for basic classification success metric computation.'

        traj_length = success_episode_metrics_inputs.shape[0]

        if success_episode_metrics_truncation_start_idx is None or success_episode_metrics_truncation_start_idx == 0:
            success_episode_metrics_truncation_start_idx = max(traj_length - self.effective_horizon, 0)
            
        if success_episode_metrics_status == True:
            
            if loss_fn_method_name in ['our_method', 'value_iteration_baseline', 'mc_baseline', 'mc_dist_baseline']:
                steps_until_success = utils.computation_utils.compute_steps_until_success(values = success_episode_metrics_inputs, bellman_gamma = bellman_gamma, method_name = loss_fn_method_name, reward_normalization_constant = reward_normalization_constant)
                indicator = steps_until_success[success_episode_metrics_truncation_start_idx: ] <= traj_length - success_episode_metrics_truncation_start_idx
            elif loss_fn_method_name in ['basic_regression_baseline', 'basic_classification_baseline']:
                if loss_fn_method_name == 'basic_classification_baseline':
                    pred = utils.computation_utils.convert_logits_to_reachability_labels(logits = success_episode_metrics_inputs, conversion_threshold = kwargs['logit_conversion_threshold'])
                else:
                    pred = success_episode_metrics_inputs
                indicator = pred[success_episode_metrics_truncation_start_idx: ] <= 0 

            return indicator.squeeze().float().mean()
        else:
            return torch.tensor(float('nan'), device = success_episode_metrics_inputs.device)



@register_loss_fn(loss_fn_name = 'Failure_Episode_Metrics')
class FailureEpisodeMetrics(LossFn):
    def __init__(self, effective_horizon: int, loss_weight: float = 0., name: str = 'Failure_Episode_Metrics', **kwargs):
        super().__init__(name = name, loss_weight = loss_weight)
        self.effective_horizon = effective_horizon
    
    @override
    def compute_loss(self, failure_episode_metrics_input: torch.Tensor, failure_episode_metrics_status: bool, loss_fn_method_name:str, bellman_gamma: float = None, reward_normalization_constant: int = None, **kwargs):
        if loss_fn_method_name in ['value_iteration_baseline', 'mc_baseline', 'mc_dist_baseline']:
            assert reward_normalization_constant is not None, 'reward normalization constant is missing for value iteration baseline in FailureEpisodeMetrics computation'
        elif loss_fn_method_name == 'basic_classification':
            assert 'logit_conversion_threshold' in kwargs and kwargs['logit_conversion_threshold'] >= 0., f'Logit conversion threshold missing for basic classification failure metric computation.'

        if failure_episode_metrics_status:
            if loss_fn_method_name in ['value_iteration_baseline', 'our_method', 'mc_baseline', 'mc_dist_baseline']:
                # compute the steps until success using definition of bellman update 
                steps_until_success = utils.computation_utils.compute_steps_until_success(values = failure_episode_metrics_input, bellman_gamma = bellman_gamma, method_name = loss_fn_method_name, reward_normalization_constant = reward_normalization_constant)
                # compute gt steps untils success 
                target = torch.arange(start = failure_episode_metrics_input.shape[0] - 1, end = -1, step = -1, device = failure_episode_metrics_input.device).reshape(-1, 1)
                indicator = steps_until_success >= self.effective_horizon
            elif loss_fn_method_name in ['basic_regression_baseline', 'basic_classification_baseline']:
                if loss_fn_method_name == 'basic_classification_baseline':
                    pred = utils.computation_utils.convert_logits_to_reachability_labels(logits = failure_episode_metrics_input, conversion_threshold = kwargs['logit_conversion_threshold'])
                else:
                    pred = failure_episode_metrics_input
                indicator = pred > 0

            return indicator.squeeze().float().mean()
        else:
            return torch.tensor(float('nan'), device = failure_episode_metrics_input.device)
        

@register_loss_fn(loss_fn_name='Composite_Loss')
class CompositeLossFn():
    def __init__(self, loss_fn_info_arr: list):
        self.loss_fn_info_arr = loss_fn_info_arr
        self.loss_fn_dict = {}
        # initialize individual loss fn
        for loss_fn_info in loss_fn_info_arr:
            loss_type = loss_fn_info['loss_type']
            if loss_type not in LOSS_FN_REGISTRY:
                raise NotImplementedError('loss function {:s} is not implemented. Exit'.format(loss_type))
            loss_name = loss_fn_info['loss_name'] if 'loss_name' in loss_fn_info else loss_type
            self.loss_fn_dict[loss_name] = LOSS_FN_REGISTRY[loss_type](**loss_fn_info)

        # stores all the loss function names
        self.loss_fn_name_arr = [loss_fn_info['loss_name'] for loss_fn_info in self.loss_fn_info_arr]

    def compute_loss(self, input_dict):
        loss_dict = {}
        for loss_fn_name, loss_fn in self.loss_fn_dict.items():
            loss = loss_fn.compute_loss(**input_dict)
            if isinstance(loss, dict):
                # When PER is used, loss functions return dict with reduced and unreduced
                reduced_loss = loss['reduced_loss']
                unreduced_loss = loss['unreduced_loss']
                loss_dict[loss_fn_name] = {'loss': reduced_loss, 'loss_weight': loss_fn.loss_weight, 'loss_name': loss_fn_name}
                loss_dict['per_loss'] = {'loss': unreduced_loss, 'loss_weight': 0., 'loss_name': loss_fn_name + '_unreduced'}
            else:
                # When PER is not used, loss functions return scalar
                loss_dict[loss_fn_name] = {'loss': loss, 'loss_weight': loss_fn.loss_weight, 'loss_name': loss_fn_name}
        return loss_dict