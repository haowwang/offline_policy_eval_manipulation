import os, sys
import logging
from abc import ABC, abstractmethod
from typing import override, Dict, Any
import torch
import numpy as np
import matplotlib.pyplot as plt
import utils

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

METHOD_REGISTRY = {}


def get_method_configs(method_name):
    if method_name not in METHOD_REGISTRY:
        raise NotImplementedError('Method configs not implemented for method *{:s}*'.format(method_name))
    else:
        return METHOD_REGISTRY[method_name]()

def register_method(cls):
    instance = cls()
    METHOD_REGISTRY[instance.method_name] = cls
    return cls


class MethodConfigs(ABC):

    @property
    @abstractmethod
    def method_name(self):
        pass

    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def build_loss_input(self):
        pass

    @abstractmethod
    def build_eval_loss_input(self):
        pass

    @abstractmethod
    def update_plot(self):
        pass

    @abstractmethod
    def get_batch_size(self):
        """get batch size in the training loop"""
        pass

    @abstractmethod
    def get_dataset_length(self, dataset):
        """Get the length of dataset based on method's data structure"""
        pass
    
    @abstractmethod
    def get_dataset_item(self, dataset, index):
        """Get a single item from dataset based on method's data structure"""
        pass

    @abstractmethod
    def curate_dataset(self, dataset):
        pass

    @abstractmethod
    def get_dataset_success_fail_indices(self, dataset):
        pass

    @abstractmethod
    def compute_input_stats(self, dataset):
        pass

    @abstractmethod
    def input_standardization(self, dataset):
        pass


@register_method
class OurMethodConfigs(MethodConfigs):

    @property
    @override
    def method_name(self):
        return 'our_method'
    
    @override
    def forward(self, model: torch.nn.Module, model_input: Dict[str, torch.Tensor]):
        v_x = model(model_input['x_curr'])
        v_x_next = model(model_input['x_next'])
        return {'v_x': v_x, 'v_x_next': v_x_next}

    @override
    def build_loss_input(self, model_output: Dict[str, torch.Tensor], gt: Dict[str, torch.Tensor]):
        return {
            'v_x': model_output['v_x'],
            'v_x_next': model_output['v_x_next'],
            'l_x': gt['lx_label'],
            'boundary_mask': gt['boundary_mask'],
            'bellman_loss_excl_mask': gt['bellman_loss_excl_mask'],
            'loss_fn_method_name': self.method_name,
            'lx_aux': gt['lx_aux_label'] if 'lx_aux_label' in gt else None
        }
        
    @override
    def build_eval_loss_input(self, episode_data, model_output, experiment_parameters, dataloader = None):
        device = model_output.device
        lx_label_tensor = episode_data['lx_label_eval_tensor'].squeeze(0).to(device)
        gt_bellman_target = episode_data['gt_bellman_update_target'].squeeze(0).to(device)
        eval_label = episode_data['eval_label_tensor'].squeeze(0).to(device)
        success_status = episode_data['success_status'].item()
        episode_idx = episode_data['episode_idx'].item()
        if dataloader.dataset.traj_truncation_arr is not None and success_status == True:
            truncation_start_idx = utils.computation_utils.get_traj_truncation_start_idx(traj_truncation_arr = dataloader.dataset.traj_truncation_arr, episode_idx = episode_idx)
        else:
            truncation_start_idx = 0

        return{
            'v_x': model_output[:-1], 'v_x_next': model_output[1:], 'l_x': lx_label_tensor[:-1], # bellman target loss
            'regression_loss_output': model_output, 'regression_loss_target': gt_bellman_target, # gt bellman regression loss
            'confusion_metrics_pred': model_output, 'confusion_metrics_target': eval_label,
            'predictive_step_metrics_input': model_output, 'predictive_step_metrics_success_status': success_status, 
            'success_episode_metrics_inputs':model_output, 'success_episode_metrics_status': success_status,
            'failure_episode_metrics_input': model_output, 'failure_episode_metrics_status': not success_status,
            'loss_fn_method_name': self.method_name,
            'bellman_gamma': dataloader.dataset.bellman_gamma,
            'task_effective_horizon': experiment_parameters['experiment_effective_horizon'],
            'lx_aux': episode_data['lx_aux_label_tensor'].squeeze(0)[:-1].to(device) if 'lx_aux_label_tensor' in episode_data else None,
            'success_episode_metrics_truncation_start_idx': truncation_start_idx
        }
        
    @override
    def update_plot(self, ax, episode_data, model_output, dataloader):
        lx_label = episode_data['lx_label_eval_tensor'].squeeze(0).numpy()

        if dataloader.dataset.method_specific_params['lx_label_mode'] == 'vx_pass_through':
            bellman_update_target = utils.computation_utils.compute_bellman_pass_through_update_target_episopde(v_x = model_output, l_x = lx_label, bellman_gamma = dataloader.dataset.bellman_gamma, method_name = self.method_name)
        else:
            bellman_update_target = utils.computation_utils.compute_bellman_update_target_episopde(v_x = model_output, l_x = lx_label, bellman_gamma = dataloader.dataset.bellman_gamma, method_name = self.method_name)
        bellman_update_target_gt = episode_data['gt_bellman_update_target'].numpy().squeeze()

        ax.plot(np.arange(model_output.shape[0]), model_output, linestyle = '--', label = 'model output')
        ax.plot(np.arange(model_output.shape[0]), bellman_update_target, label = 'Bellman target')
        ax.plot(np.arange(model_output.shape[0]), bellman_update_target_gt, label = 'Bellman target gt')

        # if dataloader.dataset.method_specific_params['lx_label_network_path'] is not None:
        #     ax.plot(np.arange(model_output.shape[0]), lx_label, label = 'lx label')

    @override
    def get_batch_size(self, model_input: Dict[str, torch.Tensor])-> int : 
        return model_input['x_curr'].shape[0]
    
    @override
    def get_dataset_length(self, dataset):
        """Returns number of samples for our_method"""
        return dataset.image_embs_curr_tensor.shape[0]
    
    @override
    def get_dataset_item(self, dataset, index):
        """Returns model_input and gt dictionaries for our_method"""
        model_input = {
            'x_curr': dataset.image_embs_curr_tensor[index],
            'x_next': dataset.image_embs_next_tensor[index]
        }
        gt = {
            'lx_label': dataset.lx_label_tensor[index],
            'eval_label': dataset.eval_label_tensor[index],
            'boundary_mask': dataset.boundary_mask[index],
            'bellman_loss_excl_mask': dataset.bellman_lost_excl_tensor[index]
        }
        return model_input, gt
    
    @override
    def curate_dataset(self, dataset):
        # load (selected) episode data
        episode_counter = 0
        num_success_episode = 0

        if dataset.method_specific_params['lx_label_network_path'] is not None:
            use_custom_lx = True
            # config the lx label network
            lx_label_network = utils.training_utils.load_lx_label_network(lx_label_network_path = dataset.method_specific_params['lx_label_network_path'], device = dataset.device)
        else:
            use_custom_lx = False

        for episode_idx in dataset.requested_episode_index_arr:
            
            episode_data_key = 'episode_{:d}'.format(episode_idx)
            episode_data = dataset.data[episode_data_key]

            episode_success_status = episode_data['success_status'].item()
            episode_length = episode_data['image_embs_tensor'].shape[0]
            image_embs_tensor_ind = episode_data['image_embs_tensor']
            image_embs_curr_tensor_ind = image_embs_tensor_ind

            # last row of the image emb tensor should not be used in bellman loss computation
            image_embs_next_tensor_ind = torch.ones_like(image_embs_tensor_ind)
            image_embs_next_tensor_ind[:-1, :] = image_embs_tensor_ind[1:, :]
            image_embs_next_tensor_ind[-1] = -100 * torch.ones_like(image_embs_tensor_ind[0, :]) 
            image_embs_next_tensor_ind = image_embs_next_tensor_ind
            bellman_lost_excl_tensor_ind = torch.zeros((episode_length, 1), dtype = torch.bool)
            bellman_lost_excl_tensor_ind[-1] = True

            # eval labels 
            eval_label_tensor_ind = episode_data['eval_label_tensor']

            # boundary mask
            boundary_mask_ind = torch.zeros((episode_length, 1), dtype = torch.bool)
            boundary_mask_ind[-dataset.method_specific_params['boundary_condition_steps']:] = True

            # lx label
            if use_custom_lx == True:
                lx_label_eval_tensor_ind = self.generate_custom_lx_labels(dataset = dataset, lx_label_network = lx_label_network, inputs = image_embs_tensor_ind, label_ub = 1., label_lb = -1., final_step_label = -1. if episode_success_status == True else 1., mode = dataset.method_specific_params['lx_label_mode'])

                # lx label used in training. last label propagate backward for a few more steps
                lx_label_tensor_ind = lx_label_eval_tensor_ind.clone()
                lx_label_tensor_ind[-dataset.method_specific_params['lx_positive_steps']:] = lx_label_tensor_ind[-1]

            else: # label lx using reachability definition
                lx_label_tensor_ind = torch.ones((episode_length, 1))
                lx_label_eval_tensor_ind = torch.ones((episode_length, 1))
                if episode_success_status == True:
                    lx_label_tensor_ind[-dataset.method_specific_params['lx_positive_steps']:] = -1.
                    lx_label_eval_tensor_ind[-1] = -1.
            episode_data['lx_label_eval_tensor'] = lx_label_eval_tensor_ind

            if episode_counter == 0:
                dataset.image_embs_curr_tensor = image_embs_curr_tensor_ind
                dataset.image_embs_next_tensor = image_embs_next_tensor_ind
                dataset.bellman_lost_excl_tensor = bellman_lost_excl_tensor_ind
                dataset.eval_label_tensor = eval_label_tensor_ind
                dataset.boundary_mask = boundary_mask_ind
                dataset.lx_label_tensor = lx_label_tensor_ind
                dataset.image_embs_tensor = image_embs_tensor_ind # only used for dataset normalization stats
            else:
                dataset.image_embs_curr_tensor = torch.cat((dataset.image_embs_curr_tensor, image_embs_curr_tensor_ind), dim = 0)
                dataset.image_embs_next_tensor = torch.cat((dataset.image_embs_next_tensor, image_embs_next_tensor_ind), dim = 0)
                dataset.bellman_lost_excl_tensor = torch.cat((dataset.bellman_lost_excl_tensor, bellman_lost_excl_tensor_ind), dim = 0)
                dataset.lx_label_tensor = torch.cat((dataset.lx_label_tensor, lx_label_tensor_ind), dim = 0)
                dataset.eval_label_tensor = torch.cat((dataset.eval_label_tensor, eval_label_tensor_ind), dim = 0)
                dataset.boundary_mask = torch.cat((dataset.boundary_mask, boundary_mask_ind), dim = 0)
                dataset.image_embs_tensor = torch.cat((dataset.image_embs_tensor, image_embs_tensor_ind), dim = 0)
               
            if episode_data['success_status'].item() == True:
                num_success_episode += 1
            episode_counter += 1

            # compute gt bellman update target 
            if dataset.bellman_gamma is not None:
                traj_length = image_embs_curr_tensor_ind.shape[0]

                gt_bellman_update_target = torch.ones((traj_length, 1))
                gt_bellman_update_target[-1] = lx_label_eval_tensor_ind[-1]
                for step_idx in range(traj_length - 2, -1, -1):
                    if use_custom_lx == True and dataset.method_specific_params['lx_label_mode'] == 'vx_pass_through':
                        gt_bellman_update_target[step_idx] = utils.computation_utils.compute_bellman_pass_through_update_target(v_x_next = gt_bellman_update_target[step_idx + 1], l_x = lx_label_eval_tensor_ind[step_idx], bellman_gamma = dataset.bellman_gamma, method_name = dataset.method_name)
                    else:
                        gt_bellman_update_target[step_idx] = utils.computation_utils.compute_bellman_update_target(v_x_next = gt_bellman_update_target[step_idx + 1], l_x = lx_label_eval_tensor_ind[step_idx], bellman_gamma = dataset.bellman_gamma, method_name = dataset.method_name)
               
                episode_data['gt_bellman_update_target'] = gt_bellman_update_target

        dataset.num_success_episode = num_success_episode
        assert dataset.num_requested_episodes == episode_counter

        # sanity check: check num samples consistent across all data 
        assert dataset.image_embs_curr_tensor.shape[0] == dataset.image_embs_next_tensor.shape[0] == dataset.lx_label_tensor.shape[0] == dataset.eval_label_tensor.shape[0] == dataset.boundary_mask.shape[0], 'Inputs and outputs have different number of elements'

    @override
    def get_dataset_success_fail_indices(self, dataset):
        is_success = (dataset.eval_label_tensor == -1).squeeze()
        is_fail = (dataset.eval_label_tensor == 1).squeeze()
        return is_success, is_fail

    @override
    def compute_input_stats(self, dataset):
        print('Computing input stats')
        input_mean = torch.mean(dataset.image_embs_tensor[:, -dataset.proprio_dim: ], dim = 0, keepdim = True)
        input_std = torch.std(dataset.image_embs_tensor[:, -dataset.proprio_dim: ], dim = 0, keepdim = True)
        assert input_mean.shape[1] == dataset.proprio_dim and input_std.shape[1] == dataset.proprio_dim
        dataset.input_stats = {'input_mean': input_mean, 'input_std': input_std}
        del dataset.image_embs_tensor

    @override
    def input_standardization(self, dataset):
        assert hasattr(dataset, 'input_stats'), 'input_stats does not exist'
        dataset.image_embs_curr_tensor[:, -dataset.proprio_dim: ] = (dataset.image_embs_curr_tensor[:, -dataset.proprio_dim: ] - dataset.input_stats['input_mean']) / dataset.input_stats['input_std']
        dataset.image_embs_next_tensor[:, -dataset.proprio_dim: ] = (dataset.image_embs_next_tensor[:, -dataset.proprio_dim: ] - dataset.input_stats['input_mean']) / dataset.input_stats['input_std']

    def generate_custom_lx_labels(self, dataset, lx_label_network, inputs, label_ub, label_lb, final_step_label, mode: str)-> torch.tensor:
       
        episode_length = inputs.shape[0]
        inputs = inputs.to(dataset.device)
        raw_labels = lx_label_network(inputs)

        if mode == 'lx':
            if final_step_label == 1:
                # Clamp the raw labels between label_lb and label_ub
                labels = torch.clamp(raw_labels, min=label_lb, max=label_ub)
                
            elif final_step_label == -1:
                labels = torch.ones((inputs.shape[0], 1))
        elif mode in ['vx', 'vx_pass_through']:
            failure_episode_step_buffer = 1
            if final_step_label == -1: # success
                steps_until_success = torch.arange(start = episode_length - 1, end = - 1, step = -1)
                max_values = utils.computation_utils.compute_values_from_steps_until_success(steps_until_success=steps_until_success, bellman_gamma = dataset.bellman_gamma, method_name = dataset.method_name).to(dataset.device).reshape(-1, 1)
                labels = torch.clamp(raw_labels, min = torch.tensor([label_lb], device = dataset.device).expand(raw_labels.shape), max = max_values)
            elif final_step_label == 1: # failure
                steps_until_success = torch.arange(start = (episode_length - 1) + failure_episode_step_buffer, end = failure_episode_step_buffer - 1, step = -1)
                min_values = utils.computation_utils.compute_values_from_steps_until_success(steps_until_success=steps_until_success, bellman_gamma = dataset.bellman_gamma, method_name = dataset.method_name).to(dataset.device).reshape(-1, 1)
                labels = torch.clamp(raw_labels, min = min_values, max = torch.tensor([label_ub], device = dataset.device).expand(raw_labels.shape))

        labels[-1] = final_step_label

        return labels.detach().cpu()



@register_method
class ValueIterationBaselineConfigs(MethodConfigs):

    @property
    @override
    def method_name(self):
        return 'value_iteration_baseline'
    
    @override
    def forward(self, model: torch.nn.Module, model_input: Dict[str, torch.Tensor]):
        v_x = model(model_input['x_curr'])
        v_x_next = model(model_input['x_next'])
        return {'v_x': v_x, 'v_x_next': v_x_next}

    @override
    def build_loss_input(self, model_output: Dict[str, torch.Tensor], gt: Dict[str, torch.Tensor]):
        return {
            'v_x': model_output['v_x'],
            'v_x_next': model_output['v_x_next'],
            'l_x': gt['lx_label'],
            'boundary_mask': gt['boundary_mask'],
            'bellman_loss_excl_mask': gt['bellman_loss_excl_mask'],
            'loss_fn_method_name': self.method_name
        }
        
    @override
    def build_eval_loss_input(self, episode_data, model_output, experiment_parameters, dataloader):
        device = model_output.device
        lx_label_tensor = episode_data['lx_label_tensor'].squeeze(0).to(device)
        gt_bellman_target = episode_data['gt_bellman_update_target'].squeeze(0).to(device)
        eval_label = episode_data['eval_label_tensor'].squeeze(0).to(device)
        success_status = episode_data['success_status'].item()
        episode_idx = episode_data['episode_idx']
        if dataloader.dataset.traj_truncation_arr is not None and success_status == True:
            truncation_start_idx = utils.computation_utils.get_traj_truncation_start_idx(traj_truncation_arr = dataloader.dataset.traj_truncation_arr, episode_idx = episode_idx)
        else:
            truncation_start_idx = 0
        
        return{
            'v_x': model_output[:-1], 'v_x_next': model_output[1:], 'l_x': lx_label_tensor[:-1], # bellman target loss
            'regression_loss_output': model_output, 'regression_loss_target': gt_bellman_target, # gt bellman regression loss
            'confusion_metrics_pred': model_output, 'confusion_metrics_target': eval_label,
            'predictive_step_metrics_input': model_output, 'predictive_step_metrics_success_status': success_status, 
            'success_episode_metrics_inputs':model_output, 'success_episode_metrics_status': success_status,
            'failure_episode_metrics_input': model_output, 'failure_episode_metrics_status': not success_status,
            'loss_fn_method_name': self.method_name,
            'bellman_gamma': dataloader.dataset.bellman_gamma,
            'task_effective_horizon': experiment_parameters['experiment_effective_horizon'], 
            'reward_normalization_constant': dataloader.dataset.method_specific_params['reward_normalization_constant'],
            'success_episode_metrics_truncation_start_idx': truncation_start_idx 
        }
    
    @override
    def update_plot(self, ax, episode_data, model_output, dataloader):
        lx_label = episode_data['lx_label_tensor'].squeeze(0).numpy()
        bellman_update_target = utils.computation_utils.compute_bellman_update_target_episopde(v_x = model_output, l_x = lx_label, bellman_gamma = dataloader.dataset.bellman_gamma, method_name = self.method_name)
        bellman_update_target_gt = episode_data['gt_bellman_update_target'].numpy().squeeze()

        ax.plot(np.arange(model_output.shape[0]), model_output, label = 'model output')
        ax.plot(np.arange(model_output.shape[0]), bellman_update_target, label = 'Bellman target')
        ax.plot(np.arange(model_output.shape[0]), bellman_update_target_gt, label = 'Bellman target gt')

    @override
    def get_batch_size(self, model_input: Dict[str, torch.Tensor]) -> int: 
        return model_input['x_curr'].shape[0]
    
    @override
    def get_dataset_length(self, dataset):
        """Returns number of samples for value_iteration_baseline"""
        return dataset.image_embs_curr_tensor.shape[0]
    
    @override
    def get_dataset_item(self, dataset, index):
        """Returns model_input and gt dictionaries for value_iteration_baseline"""
        model_input = {
            'x_curr': dataset.image_embs_curr_tensor[index],
            'x_next': dataset.image_embs_next_tensor[index]
        }
        gt = {
            'lx_label': dataset.lx_label_tensor[index],
            'eval_label': dataset.eval_label_tensor[index],
            'boundary_mask': dataset.boundary_mask[index],
            'bellman_loss_excl_mask': dataset.bellman_lost_excl_tensor[index]
        }
        return model_input, gt
    
    @override
    def curate_dataset(self, dataset):
        # load (selected) episode data
        episode_counter = 0
        num_success_episode = 0
        for episode_idx in dataset.requested_episode_index_arr:

            episode_data_key = 'episode_{:d}'.format(episode_idx)
            episode_data = dataset.data[episode_data_key]

            episode_success_status = episode_data['success_status'].item()
            episode_length = episode_data['image_embs_tensor'].shape[0]
            image_embs_tensor_ind = episode_data['image_embs_tensor']
            image_embs_curr_tensor_ind = image_embs_tensor_ind

            # last row of the image emb tensor should not be used in bellman loss computation
            image_embs_next_tensor_ind = torch.ones_like(image_embs_tensor_ind)
            image_embs_next_tensor_ind[:-1, :] = image_embs_tensor_ind[1:, :]
            image_embs_next_tensor_ind[-1] = -100 * torch.ones_like(image_embs_tensor_ind[0, :]) 
            image_embs_next_tensor_ind = image_embs_next_tensor_ind
            bellman_lost_excl_tensor_ind = torch.zeros((episode_length, 1), dtype = torch.bool)
            bellman_lost_excl_tensor_ind[-1] = True

            # eval labels 
            eval_label_tensor_ind = episode_data['eval_label_tensor']

            # boundary mask
            boundary_mask_ind = torch.zeros((episode_length, 1), dtype = torch.bool)
            boundary_mask_ind[-1] = True

            # lx label
            lx_label_tensor_ind = -1 * torch.ones((episode_length, 1))
            if episode_success_status == True:
                lx_label_tensor_ind[-1] = 0.
            else:
                lx_label_tensor_ind[-1] = dataset.method_specific_params['fail_episode_final_reward'] # a large negative int
            lx_label_tensor_ind = lx_label_tensor_ind / dataset.method_specific_params['reward_normalization_constant']
            episode_data['lx_label_tensor'] = lx_label_tensor_ind # store the lx label for eval/test func.

            if episode_counter == 0:
                dataset.image_embs_curr_tensor = image_embs_curr_tensor_ind
                dataset.image_embs_next_tensor = image_embs_next_tensor_ind
                dataset.bellman_lost_excl_tensor = bellman_lost_excl_tensor_ind
                dataset.eval_label_tensor = eval_label_tensor_ind
                dataset.boundary_mask = boundary_mask_ind
                dataset.lx_label_tensor = lx_label_tensor_ind
            else:
                dataset.image_embs_curr_tensor = torch.cat((dataset.image_embs_curr_tensor, image_embs_curr_tensor_ind), dim = 0)
                dataset.image_embs_next_tensor = torch.cat((dataset.image_embs_next_tensor, image_embs_next_tensor_ind), dim = 0)
                dataset.bellman_lost_excl_tensor = torch.cat((dataset.bellman_lost_excl_tensor, bellman_lost_excl_tensor_ind), dim = 0)
                dataset.lx_label_tensor = torch.cat((dataset.lx_label_tensor, lx_label_tensor_ind), dim = 0)
                dataset.eval_label_tensor = torch.cat((dataset.eval_label_tensor, eval_label_tensor_ind), dim = 0)
                dataset.boundary_mask = torch.cat((dataset.boundary_mask, boundary_mask_ind), dim = 0)
            if episode_data['success_status'].item() == True:
                num_success_episode += 1
            episode_counter += 1

            # compute gt bellman update target 
            if dataset.bellman_gamma is not None:
                traj_length = image_embs_curr_tensor_ind.shape[0]
                gt_bellman_update_target = torch.ones((traj_length, 1))
                gt_bellman_update_target[-1] = lx_label_tensor_ind[-1]
                for step_idx in range(traj_length - 2, -1, -1):
                    gt_bellman_update_target[step_idx] = utils.computation_utils.compute_bellman_update_target(v_x_next = gt_bellman_update_target[step_idx + 1], l_x = lx_label_tensor_ind[step_idx], bellman_gamma = dataset.bellman_gamma, method_name = dataset.method_name)
                episode_data['gt_bellman_update_target'] = gt_bellman_update_target

        dataset.num_success_episode = num_success_episode
        assert dataset.num_requested_episodes == episode_counter

        # sanity check: check num samples consistent across all data 
        assert dataset.image_embs_curr_tensor.shape[0] == dataset.image_embs_next_tensor.shape[0] == dataset.lx_label_tensor.shape[0] == dataset.eval_label_tensor.shape[0] == dataset.boundary_mask.shape[0], 'Inputs and outputs have different number of elements'

    @override
    def get_dataset_success_fail_indices(self, dataset):
        is_success = (dataset.eval_label_tensor == -1).squeeze()
        is_fail = (dataset.eval_label_tensor == 1).squeeze()
        return is_success, is_fail

    @override
    def compute_input_stats(self, dataset):
        pass

    @override
    def input_standardization(self, dataset):
        pass



@register_method
class MonteCarloBaselineConfigs(MethodConfigs):

    @property
    @override
    def method_name(self):
        return 'mc_baseline'
    
    @override
    def forward(self, model: torch.nn.Module, model_input: Dict[str, torch.Tensor]):
        model_output = model(model_input['model_input'])
        return {'output': model_output}

    @override
    def build_loss_input(self, model_output: Dict[str, torch.Tensor], gt: Dict[str, torch.Tensor]):
        return {
            'regression_loss_output': model_output['output'],
            'regression_loss_target': gt['regression_label']
        }
        
    @override
    def build_eval_loss_input(self, episode_data, model_output, experiment_parameters, dataloader):
        device = model_output.device
        eval_label = episode_data['eval_label_tensor'].squeeze(0).to(device)
        regression_label = episode_data['regression_label_tensor'].squeeze(0).to(device)
        success_status = episode_data['success_status'].item()
        episode_idx = episode_data['episode_idx']
        if dataloader.dataset.traj_truncation_arr is not None and success_status == True:
            truncation_start_idx = utils.computation_utils.get_traj_truncation_start_idx(traj_truncation_arr = dataloader.dataset.traj_truncation_arr, episode_idx = episode_idx)
        else:
            truncation_start_idx = 0
        
        return {
            'failure_episode_metrics_input': model_output, 'failure_episode_metrics_status': not success_status,
            'success_episode_metrics_inputs':model_output, 'success_episode_metrics_status': success_status,
            'predictive_step_metrics_input': model_output, 'predictive_step_metrics_success_status': success_status,
            'confusion_metrics_pred': model_output, 'confusion_metrics_target': eval_label,
            'regression_loss_output': model_output, 'regression_loss_target': regression_label,
            'task_effective_horizon': experiment_parameters['experiment_effective_horizon'],
            'success_episode_metrics_truncation_start_idx': truncation_start_idx, 
            'reward_normalization_constant': dataloader.dataset.method_specific_params['reward_normalization_constant'],
            'loss_fn_method_name': self.method_name
        }
    
    @override
    def update_plot(self, ax, episode_data, model_output, dataloader):
        ax.plot(np.arange(model_output.shape[0]), model_output, label = 'model output')

    @override
    def get_batch_size(self, model_input: Dict[str, torch.Tensor]) -> int: 
        return model_input['model_input'].shape[0]
    
    @override
    def get_dataset_length(self, dataset):
        """Returns number of samples for value_iteration_baseline"""
        return dataset.image_embs_tensor.shape[0]
    
    @override
    def get_dataset_item(self, dataset, index):
        """Returns model_input and gt dictionaries for value_iteration_baseline"""
        model_input = {
            'model_input': dataset.image_embs_tensor[index]
        }
        gt = {
            'regression_label': dataset.regression_label_tensor[index]
        }
        return model_input, gt
    
    @override
    def curate_dataset(self, dataset):
        episode_counter = 0
        num_success_episode = 0
        final_episode_final_reward = dataset.method_specific_params['final_episode_final_reward'] 

        for episode_idx in dataset.requested_episode_index_arr:

            episode_data_key = 'episode_{:d}'.format(episode_idx)
            episode_data = dataset.data[episode_data_key]
            episode_success_status = episode_data['success_status'].item()

            image_embs_tensor_ind = episode_data['image_embs_tensor']
            eval_label_tensor_ind = episode_data['eval_label_tensor']
            
            # regression labels
            episode_length = image_embs_tensor_ind.shape[0]
            if episode_success_status == True:
                regression_label_tensor_ind = torch.arange(start = -(episode_length - 1), end = 1, step = 1).reshape(-1, 1).float()
            else:
                regression_label_tensor_ind = torch.arange(start = -(episode_length - 1) + final_episode_final_reward, end = final_episode_final_reward + 1, step = 1).reshape(-1, 1).float()
            assert regression_label_tensor_ind.shape[0] == episode_length
            regression_label_tensor_ind = regression_label_tensor_ind / dataset.method_specific_params['reward_normalization_constant']
            episode_data['regression_label_tensor'] = regression_label_tensor_ind

            if episode_counter == 0:
                dataset.image_embs_tensor = image_embs_tensor_ind
                dataset.regression_label_tensor = regression_label_tensor_ind
                dataset.eval_label_tensor = eval_label_tensor_ind
            else:
                dataset.image_embs_tensor = torch.cat((dataset.image_embs_tensor, image_embs_tensor_ind), dim = 0)
                dataset.regression_label_tensor = torch.cat((dataset.regression_label_tensor, regression_label_tensor_ind), dim = 0)
                dataset.eval_label_tensor = torch.cat((dataset.eval_label_tensor, eval_label_tensor_ind), dim = 0)

            if episode_data['success_status'].item() == True:
                num_success_episode += 1
            episode_counter += 1
        assert dataset.image_embs_tensor.shape[0] == dataset.regression_label_tensor.shape[0]
        dataset.num_success_episode = num_success_episode
        assert dataset.num_requested_episodes == episode_counter

    @override
    def get_dataset_success_fail_indices(self, dataset):
        is_success = (dataset.eval_label_tensor == -1).squeeze()
        is_fail = (dataset.eval_label_tensor == 1).squeeze()
        return is_success, is_fail

    @override
    def compute_input_stats(self, dataset):
        pass

    @override
    def input_standardization(self, dataset):
        pass



@register_method
class MonteCarloDistributionalBaselineConfigs(MethodConfigs):

    @property
    @override
    def method_name(self):
        return 'mc_dist_baseline'
    
    @override
    def forward(self, model: torch.nn.Module, model_input: Dict[str, torch.Tensor]):
        model_output = model(model_input['model_input'])
        return {'output': model_output}

    @override
    def build_loss_input(self, model_output: Dict[str, torch.Tensor], gt: Dict[str, torch.Tensor]):
        return {
            'ce_loss_output': model_output['output'],
            'ce_loss_target': gt['class_label']
        }
        
    @override
    def build_eval_loss_input(self, episode_data, model_output, experiment_parameters, dataloader):
        device = model_output.device
        # eval_label = episode_data['eval_label_tensor'].squeeze(0).to(device)
        # regression_label = episode_data['regression_label_tensor'].squeeze(0).to(device)
        class_label = episode_data['class_label_tensor'].squeeze(0).to(device)
        success_status = episode_data['success_status'].item()
        episode_idx = episode_data['episode_idx']
        if dataloader.dataset.traj_truncation_arr is not None and success_status == True:
            truncation_start_idx = utils.computation_utils.get_traj_truncation_start_idx(traj_truncation_arr = dataloader.dataset.traj_truncation_arr, episode_idx = episode_idx)
        else:
            truncation_start_idx = 0

        values = utils.computation_utils.convert_logits_to_values(logits = model_output, bin_edges = dataloader.dataset.bin_edges.to(device))
        
        return {
            'failure_episode_metrics_input': values, 'failure_episode_metrics_status': not success_status,
            'success_episode_metrics_inputs':values, 'success_episode_metrics_status': success_status,
            'predictive_step_metrics_input': values, 'predictive_step_metrics_success_status': success_status,
            'ce_loss_output': model_output, 'ce_loss_target': class_label,
            'task_effective_horizon': experiment_parameters['experiment_effective_horizon'],
            'success_episode_metrics_truncation_start_idx': truncation_start_idx, 
            'reward_normalization_constant': dataloader.dataset.method_specific_params['reward_normalization_constant'],
            'loss_fn_method_name': self.method_name
        }
    
    @override
    def update_plot(self, ax, episode_data, model_output, dataloader):
        value = utils.computation_utils.convert_logits_to_values(logits = model_output, bin_edges = dataloader.dataset.bin_edges.numpy())
        ax.plot(np.arange(model_output.shape[0]), value, label = 'model output')

    @override
    def get_batch_size(self, model_input: Dict[str, torch.Tensor]) -> int: 
        return model_input['model_input'].shape[0]
    
    @override
    def get_dataset_length(self, dataset):
        """Returns number of samples for value_iteration_baseline"""
        return dataset.image_embs_tensor.shape[0]
    
    @override
    def get_dataset_item(self, dataset, index):
        """Returns model_input and gt dictionaries for value_iteration_baseline"""
        model_input = {
            'model_input': dataset.image_embs_tensor[index]
        }
        gt = {
            'class_label': dataset.class_label_tensor[index]
        }
        return model_input, gt
    

    @override
    def curate_dataset(self, dataset):
        episode_counter = 0
        num_success_episode = 0
        final_episode_final_reward = dataset.method_specific_params['final_episode_final_reward']

        # Define binning parameters
        num_bins = dataset.method_specific_params['num_bins'] 
        min_value = (final_episode_final_reward * 2) / dataset.method_specific_params['reward_normalization_constant']
        max_value = 0.0  # Normalized value for success at final step
        
        # Create bin edges (linearly spaced between min and max normalized values)
        bin_edges = torch.linspace(min_value, max_value, num_bins + 1)
        dataset.bin_edges = bin_edges
        
        for episode_idx in dataset.requested_episode_index_arr:

            episode_data_key = 'episode_{:d}'.format(episode_idx)
            episode_data = dataset.data[episode_data_key]
            episode_success_status = episode_data['success_status'].item()

            image_embs_tensor_ind = episode_data['image_embs_tensor']
            eval_label_tensor_ind = episode_data['eval_label_tensor']
            
            # regression labels (normalized rewards)
            episode_length = image_embs_tensor_ind.shape[0]
            if episode_success_status == True:
                regression_label_tensor_ind = torch.arange(start = -(episode_length - 1), end = 1, step = 1).reshape(-1, 1).float()
            else:
                regression_label_tensor_ind = torch.arange(start = -(episode_length - 1) + final_episode_final_reward, end = final_episode_final_reward + 1, step = 1).reshape(-1, 1).float()
            assert regression_label_tensor_ind.shape[0] == episode_length
            regression_label_tensor_ind = regression_label_tensor_ind / dataset.method_specific_params['reward_normalization_constant']

            # Create class labels for cross-entropy loss
            # Bin the normalized rewards to get integer class indices
            bin_indices = torch.searchsorted(bin_edges[1:], regression_label_tensor_ind.squeeze(), right=False)
            bin_indices = torch.clamp(bin_indices, 0, num_bins - 1).reshape(-1, 1)  # Ensure indices are within valid range
            episode_data['class_label_tensor'] = bin_indices
            episode_data['regression_label_tensor'] = regression_label_tensor_ind

            if episode_counter == 0:
                dataset.image_embs_tensor = image_embs_tensor_ind
                dataset.regression_label_tensor = regression_label_tensor_ind
                dataset.eval_label_tensor = eval_label_tensor_ind
                dataset.class_label_tensor = bin_indices
            else:
                dataset.image_embs_tensor = torch.cat((dataset.image_embs_tensor, image_embs_tensor_ind), dim = 0)
                dataset.regression_label_tensor = torch.cat((dataset.regression_label_tensor, regression_label_tensor_ind), dim = 0)
                dataset.eval_label_tensor = torch.cat((dataset.eval_label_tensor, eval_label_tensor_ind), dim = 0)
                dataset.class_label_tensor = torch.cat((dataset.class_label_tensor, bin_indices), dim = 0)

            if episode_data['success_status'].item() == True:
                num_success_episode += 1
            episode_counter += 1
    
        assert dataset.image_embs_tensor.shape[0] == dataset.regression_label_tensor.shape[0]
        assert dataset.image_embs_tensor.shape[0] == dataset.class_label_tensor.shape[0]
        dataset.num_success_episode = num_success_episode
        assert dataset.num_requested_episodes == episode_counter
        
        # Store bin information for later use
        dataset.bin_edges = bin_edges
        dataset.num_bins = num_bins
    
    @override
    def get_dataset_success_fail_indices(self, dataset):
        is_success = (dataset.eval_label_tensor == -1).squeeze()
        is_fail = (dataset.eval_label_tensor == 1).squeeze()
        return is_success, is_fail
    
    @override
    def compute_input_stats(self, dataset):
        pass

    @override
    def input_standardization(self, dataset):
        pass



@register_method
class BasicRegressionBaselineConfigs(MethodConfigs):

    @property
    @override
    def method_name(self):
        return 'basic_regression_baseline'
    
    @override
    def forward(self, model: torch.nn.Module, model_input: Dict[str, torch.Tensor]):
        model_output = model(model_input['model_input'])
        return {'output': model_output}

    @override
    def build_loss_input(self, model_output: Dict[str, torch.Tensor], gt: Dict[str, torch.Tensor]):
        return {
            'regression_loss_output': model_output['output'],
            'regression_loss_target': gt['regression_label']
        }
    
    @override
    def build_eval_loss_input(self, episode_data, model_output, experiment_parameters, dataloader):
        device = model_output.device
        eval_label = episode_data['eval_label_tensor'].squeeze(0).to(device)
        success_status = episode_data['success_status'].item()
        episode_idx = episode_data['episode_idx'].item()
        if dataloader.dataset.traj_truncation_arr is not None and success_status == True:
            truncation_start_idx = utils.computation_utils.get_traj_truncation_start_idx(traj_truncation_arr = dataloader.dataset.traj_truncation_arr, episode_idx = episode_idx)
        else:
            truncation_start_idx = 0

        return {
            'failure_episode_metrics_input': model_output, 'failure_episode_metrics_status': not success_status,
            'success_episode_metrics_inputs':model_output, 'success_episode_metrics_status': success_status,
            'predictive_step_metrics_input': model_output, 'predictive_step_metrics_success_status': success_status,
            'confusion_metrics_pred': model_output, 'confusion_metrics_target': eval_label,
            'regression_loss_output': model_output, 'regression_loss_target': eval_label,
            'task_effective_horizon': experiment_parameters['experiment_effective_horizon'],
            'success_episode_metrics_truncation_start_idx': truncation_start_idx,
            'loss_fn_method_name': self.method_name
        }
        
    @override
    def update_plot(self, ax, episode_data, model_output, dataloader):
        ax.plot(np.arange(model_output.shape[0]), model_output, label = 'model output')

    @override
    def get_batch_size(self, model_input: Dict[str, torch.Tensor]) -> int: 
        return model_input['model_input'].shape[0]
    
    @override
    def get_dataset_length(self, dataset):
        """Returns number of samples for regression baseline"""
        return dataset.image_embs_tensor.shape[0]
    
    @override
    def get_dataset_item(self, dataset, index):
        """Returns model_input and gt dictionaries for regression baseline"""
        model_input = {
            'model_input': dataset.image_embs_tensor[index]
        }
        gt = {
            'regression_label': dataset.regression_label_tensor[index]
        }
        return model_input, gt
    
    @override
    def curate_dataset(self, dataset):
        # load (selected) episode data
        episode_counter = 0
        num_success_episode = 0
        for episode_idx in dataset.requested_episode_index_arr:

            episode_data_key = 'episode_{:d}'.format(episode_idx)
            episode_data = dataset.data[episode_data_key]

            image_embs_tensor_ind = episode_data['image_embs_tensor']
            regression_label_tensor_ind = episode_data['eval_label_tensor']

            if episode_counter == 0:
                dataset.image_embs_tensor = image_embs_tensor_ind
                dataset.regression_label_tensor = regression_label_tensor_ind
            else:
                dataset.image_embs_tensor = torch.cat((dataset.image_embs_tensor, image_embs_tensor_ind), dim = 0)
                dataset.regression_label_tensor = torch.cat((dataset.regression_label_tensor, regression_label_tensor_ind), dim = 0)

            if episode_data['success_status'].item() == True:
                num_success_episode += 1
            episode_counter += 1
        assert dataset.image_embs_tensor.shape[0] == dataset.regression_label_tensor.shape[0]
        dataset.num_success_episode = num_success_episode
        assert dataset.num_requested_episodes == episode_counter

    @override
    def get_dataset_success_fail_indices(self, dataset):
        pass

    @override
    def compute_input_stats(self, dataset):
        pass

    @override
    def input_standardization(self, dataset):
        pass



@register_method
class BasicClassificationBaselineConfigs(MethodConfigs):

    @property
    @override
    def method_name(self):
        return 'basic_classification_baseline'
    
    @override
    def forward(self, model: torch.nn.Module, model_input: Dict[str, torch.Tensor]):
        model_output = model(model_input['model_input'])
        return {'output': model_output}

    @override
    def build_loss_input(self, model_output: Dict[str, torch.Tensor], gt: Dict[str, torch.Tensor]):
        return {
            'classification_loss_output': model_output['output'],
            'classification_loss_target': gt['classification_label']
        }
    
    @override
    def build_eval_loss_input(self, episode_data, model_output, experiment_parameters, dataloader):
        device = model_output.device
        classification_label_tensor = episode_data['classification_label'].to(device).squeeze(0)
        eval_label = episode_data['eval_label_tensor'].squeeze(0).to(device)
        success_status = episode_data['success_status'].item()
        episode_idx = episode_data['episode_idx'].item()
        if dataloader.dataset.traj_truncation_arr is not None and success_status == True:
            truncation_start_idx = utils.computation_utils.get_traj_truncation_start_idx(traj_truncation_arr = dataloader.dataset.traj_truncation_arr, episode_idx = episode_idx)
        else:
            truncation_start_idx = 0
        
        return {
            'success_episode_metrics_inputs':model_output, 'success_episode_metrics_status': success_status,
            'failure_episode_metrics_input': model_output, 'failure_episode_metrics_status': not success_status,
            'predictive_step_metrics_input': model_output, 'predictive_step_metrics_success_status': success_status,
            'confusion_metrics_pred': model_output, 'confusion_metrics_target': eval_label,
            'classification_loss_output': model_output, 'classification_loss_target': classification_label_tensor, # test BCE loss
            'task_effective_horizon': experiment_parameters['experiment_effective_horizon'],
            'success_episode_metrics_truncation_start_idx': truncation_start_idx,
            'loss_fn_method_name': self.method_name,
            'logit_conversion_threshold': experiment_parameters['logit_conversion_threshold']
        }
    
    @override
    def update_plot(self, ax, episode_data, model_output, dataloader):
        plot_output = utils.computation_utils.convert_logits_to_reachability_labels(logits = torch.from_numpy(model_output), conversion_threshold = 0.5)
        ax.plot(np.arange(model_output.shape[0]), plot_output, label = 'model output')
   
    @override
    def get_batch_size(self, model_input: Dict[str, torch.Tensor]) -> int: 
        return model_input['model_input'].shape[0]

    @override
    def get_dataset_length(self, dataset):
        """Returns number of samples for classification baseline"""
        return dataset.image_embs_tensor.shape[0]
    
    @override
    def get_dataset_item(self, dataset, index):
        """Returns model_input and gt dictionaries for classification baseline"""
        model_input = {
            'model_input': dataset.image_embs_tensor[index]
        }
        gt = {
            'classification_label': dataset.classification_label_tensor[index]
        }
        return model_input, gt

    @override
    def curate_dataset(self, dataset):
        # load (selected) episode data
        episode_counter = 0
        num_success_episode = 0
        for episode_idx in dataset.requested_episode_index_arr:

            episode_data_key = 'episode_{:d}'.format(episode_idx)
            episode_data = dataset.data[episode_data_key]

            image_embs_tensor_ind = episode_data['image_embs_tensor']
            classification_label_tensor_ind = torch.ones((image_embs_tensor_ind.shape[0], 1)) if episode_data['success_status'].item() == True else torch.zeros((image_embs_tensor_ind.shape[0], 1))
            episode_data['classification_label'] = classification_label_tensor_ind

            if episode_counter == 0:
                dataset.image_embs_tensor = image_embs_tensor_ind
                dataset.classification_label_tensor = classification_label_tensor_ind
            else:
                dataset.image_embs_tensor = torch.cat((dataset.image_embs_tensor, image_embs_tensor_ind), dim = 0)
                dataset.classification_label_tensor = torch.cat((dataset.classification_label_tensor, classification_label_tensor_ind), dim = 0)

            if episode_data['success_status'].item() == True:
                num_success_episode += 1
            episode_counter += 1
        assert dataset.image_embs_tensor.shape[0] == dataset.classification_label_tensor.shape[0]
        dataset.num_success_episode = num_success_episode
        assert dataset.num_requested_episodes == episode_counter

    @override
    def get_dataset_success_fail_indices(self, dataset):
        pass

    @override
    def compute_input_stats(self, dataset):
        pass

    @override
    def input_standardization(self, dataset):
        pass
