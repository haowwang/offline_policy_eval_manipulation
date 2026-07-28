import os, sys
import torch
from abc import abstractmethod
from torch.utils.data import DataLoader
import utils
from loss_fn import CompositeLossFn
import utils.training_utils
from tqdm import tqdm
from typing import override, Optional, Dict, Any
import numpy as np
import wandb
import utils
from torch.optim.lr_scheduler import CosineAnnealingLR

import matplotlib.pyplot as plt

from methods import MethodConfigs


class Experiment():
    def __init__(self, name, mode, device, method_configs: MethodConfigs, experiment_parameters: Dict[str, Any], train_info_logger = None, train_loss_fn: CompositeLossFn = None, eval_loss_fn: CompositeLossFn = None, test_loss_fn: CompositeLossFn = None):
        self.name = name
        self.method_configs = method_configs
        self.method_name = self.method_configs.method_name
        assert mode in ['train', 'eval']
        self.mode = mode
        self.experiment_parameters = experiment_parameters

        assert device in ['cpu', 'gpu']
        if device == 'gpu':
            assert torch.cuda.is_available()
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        if self.mode == 'train':
            assert train_info_logger is not None, 'train stats logger is None'
            assert train_loss_fn is not None, 'train loss fn is missing'
            assert eval_loss_fn is not None, 'eval loss fn is missing'
            assert test_loss_fn is not None, 'test loss fn is missing'
            self.train_info_logger = train_info_logger
            self.experiment_hyperparameters = self.train_info_logger.experiment_hyperparameters
            self.train_loss_fn = train_loss_fn
            self.eval_loss_fn = eval_loss_fn
            self.test_loss_fn = test_loss_fn

        
    @abstractmethod
    def train(self, model: torch.nn.Module, train_dataloader: DataLoader, hyperparams_dict: dict, loss_fn:CompositeLossFn,  
                    eval_dataloader: DataLoader = None, **kwargs):
        pass

    @abstractmethod
    def eval(self, **kwargs):
        pass



class PolicyEvalExperiment(Experiment):
    def __init__(self, name: str, mode: str, method_configs: MethodConfigs, experiment_parameters: Dict[str, Any], device, train_info_logger = None, train_loss_fn: CompositeLossFn = None, eval_loss_fn: CompositeLossFn = None, test_loss_fn: CompositeLossFn = None):

        super().__init__(name = name, mode = mode, method_configs = method_configs, experiment_parameters = experiment_parameters, device = device, train_info_logger = train_info_logger, train_loss_fn = train_loss_fn, eval_loss_fn = eval_loss_fn, test_loss_fn = test_loss_fn)

    @override
    def train(self, model: torch.nn.Module, train_dataloader: DataLoader,  
        eval_dataloader: DataLoader = None, test_dataloader: DataLoader = None, replay_buffer = None):
        
        model.to(self.device)
        model.requires_grad_(True)

        if replay_buffer is not None:
            use_per = True
        else:
            use_per = False

        # hyperparameters
        lr = self.experiment_hyperparameters['lr']
        total_epoch = self.experiment_hyperparameters['epoch']

        optimizer = torch.optim.AdamW(lr = lr, params = model.parameters(), weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max = len(train_dataloader) * total_epoch, eta_min = 0.5 * lr)

        with tqdm(total = len(train_dataloader) * total_epoch) as pbar:
            # epoch loop
            for epoch_idx in range(total_epoch):
                # batch loop
                batch_loss_dict = None
                for model_input, gt in train_dataloader:

                    if use_per:
                        # push data into the replay buffer
                        combined_data = {**{f"input_{k}": v for k, v in model_input.items()},
                                        **{f"gt_{k}": v for k, v in gt.items()}}
                        replay_buffer.extend(combined_data)

                         # accumulate enough samples in the replay buffer
                        if len(replay_buffer) < 1e3:
                            continue

                        # Train for multiple gradient steps per batch added
                        for _ in range(self.experiment_hyperparameters['num_per_grad_steps']):
                            
                            # update beta
                            replay_buffer.update_beta(current_step = pbar.n, total_step = pbar.total)
                            
                            # sample from the replay buffer
                            combined_data, info = replay_buffer.sample(batch_size = self.experiment_hyperparameters['batch_size'])

                            # Split back into model_input and gt
                            model_input = {k.replace("input_", ""): v for k, v in combined_data.items() if k.startswith("input_")}
                            gt = {k.replace("gt_", ""): v for k, v in combined_data.items() if k.startswith("gt_")}

                            model_input = {model_input_tensor_name: model_input_tensor.to(self.device) for model_input_tensor_name, model_input_tensor in model_input.items()}
                            gt = {gt_tensor_name: gt_tensor.to(self.device) for gt_tensor_name, gt_tensor in gt.items()}

                            model_output = self.method_configs.forward(model = model, model_input = model_input)

                            loss_fn_input_dict = self.method_configs.build_loss_input(model_output = model_output, gt = gt)
                            loss_fn_input_dict['use_per'] = True  # Add use_per flag for PER training

                            loss_dict = self.train_loss_fn.compute_loss(input_dict = loss_fn_input_dict)

                            replay_buffer.update_priority(loss_tensor = loss_dict['per_loss']['loss'], sample_indices = info['index'])
                            
                            del loss_dict['per_loss'] # delete per loss from loss dict

                            total_loss = 0.
                            for loss_fn_name, loss_info in loss_dict.items():
                                loss = loss_info['loss']
                                loss_weight = loss_info['loss_weight']
                                total_loss += loss_weight * loss

                            optimizer.zero_grad()
                            total_loss.backward()
                            optimizer.step()
                            
                            # # keeping track of all batch loss. used for epoch loss computation
                            # batch_loss_dict = utils.training_utils.track_batch_loss(composite_loss_dict=loss_dict,
                            #                                 batch_size = batch_size,
                            #                                 device = self.device,
                            #                                 batch_loss_dict = batch_loss_dict)

                    else:
                        model_input = {model_input_tensor_name: model_input_tensor.to(self.device) for model_input_tensor_name, model_input_tensor in model_input.items()}
                        gt = {gt_tensor_name: gt_tensor.to(self.device) for gt_tensor_name, gt_tensor in gt.items()}

                        model_output = self.method_configs.forward(model = model, model_input = model_input)

                        loss_fn_input_dict = self.method_configs.build_loss_input(model_output = model_output, gt = gt)
                        loss_fn_input_dict['use_per'] = False  # Not using PER in this branch

                        loss_dict = self.train_loss_fn.compute_loss(input_dict = loss_fn_input_dict)

                        total_loss = 0.
                        for loss_fn_name, loss_info in loss_dict.items():
                            loss = loss_info['loss']
                            loss_weight = loss_info['loss_weight']
                            total_loss += loss_weight * loss

                        optimizer.zero_grad()
                        total_loss.backward()
                        optimizer.step()

                    batch_size = self.method_configs.get_batch_size(model_input = model_input)
                    # keeping track of all batch loss. used for epoch loss computation
                    batch_loss_dict = utils.training_utils.track_batch_loss(
                                                    composite_loss_dict=loss_dict,
                                                    batch_size = batch_size,
                                                    batch_loss_dict = batch_loss_dict
                    )

                    pbar.update(1)
                    scheduler.step() # step the lr scheduler
                
                # compute loss statistics for the epoch
                epoch_loss_dict = utils.training_utils.compute_epoch_loss(batch_loss_dict = batch_loss_dict)
                bellman_gamma = self.train_loss_fn.loss_fn_dict['bellman_loss'].gamma if 'bellman_loss' in self.train_loss_fn.loss_fn_dict else None

                # compute additional metrics for summary
                if epoch_idx % self.train_info_logger.num_epochs_until_summary == 0 or epoch_idx == total_epoch - 1:
                    if eval_dataloader: # evaluate on training data
                        eval_loss_dict = self.test(model = model, dataloader = eval_dataloader, dataloader_type = 'eval')
                        epoch_loss_dict.update(eval_loss_dict)

                    if test_dataloader: # testing on unseen data
                        test_loss_dict = self.test(model = model, dataloader = test_dataloader, dataloader_type = 'test')
                        epoch_loss_dict.update(test_loss_dict)
                    model.train()
                
                # plotting
                if epoch_idx % self.train_info_logger.num_epochs_until_plot == 0 or epoch_idx == total_epoch - 1:
                    if eval_dataloader: # evaluate on training data
                        eval_plot_dict = self.plot_test_plots(model = model, dataloader = eval_dataloader, bellman_gamma = bellman_gamma, dataloader_type = 'eval', epoch_idx = epoch_idx)
                        epoch_loss_dict.update(eval_plot_dict)

                    if test_dataloader: # testing on unseen data
                        test_plot_dict = self.plot_test_plots(model = model, dataloader = test_dataloader, bellman_gamma = bellman_gamma, dataloader_type = 'test', epoch_idx = epoch_idx)
                        epoch_loss_dict.update(test_plot_dict)
                    plt.close('all')
                    model.train()
 
                self.train_info_logger.record_stats(epoch_loss_dict)
                self.train_info_logger.print_train_stats(epoch = epoch_idx)
                self.train_info_logger.flush(epoch = epoch_idx)
                
                if epoch_idx % self.train_info_logger.num_epochs_until_ckpt == 0 or epoch_idx == total_epoch - 1:
                    model_ckpt = {
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict()
                    }
                    if epoch_idx == total_epoch - 1:
                        epoch_idx = 'final' 
                    self.train_info_logger.save_model_ckpt(model_ckpt = model_ckpt, epoch = epoch_idx)

        self.train_info_logger.save_model_ckpt(model_ckpt = model_ckpt, epoch = 'final')
        return model


    @override
    def eval(self, model, dataloader, **kwargs):
        pass


    def plot_test_plots(self, model, dataloader, bellman_gamma: float, dataloader_type: str, epoch_idx: int, fig_save_path: str = None):
        """
        This function plot the test plots for the model
        """
        model = model.to(self.device)
        model.eval()
        with torch.no_grad():
            if dataloader.dataset.num_plots > 20:
                fig, axs = plt.subplots(10, 5, figsize=(25, 40), dpi=150)
            elif dataloader.dataset.num_plots <= 20:
                fig, axs = plt.subplots(4, 5, figsize=(30, 24), dpi=150)
            else:
                raise NotImplementedError('Too many plots. Requested num of plots = {:d}'.format(dataloader.dataset.num_plots))
            
            axs = axs.flatten()
            plot_idx = 0
            for episode_data in dataloader:
                episode_idx = episode_data['episode_idx'].item()
                if episode_idx not in dataloader.dataset.plot_episode_index_arr:
                    continue

                x_curr = episode_data['image_embs_tensor'].to(self.device).squeeze(0)
                output = model(x_curr).cpu().numpy()

                success_status = episode_data['success_status'].item()

                self.method_configs.update_plot(ax = axs[plot_idx], episode_data = episode_data, model_output = output, dataloader = dataloader)
                
                axs[plot_idx].legend()
                axs[plot_idx].set_xlabel('Time Step along Trajectory')
                axs[plot_idx].set_ylabel('Value')
                if episode_idx in dataloader.dataset.traj_exclusion_list:
                    axs[plot_idx].set_title('Episode {:d} | Success = {} | Exclude'.format(episode_idx, success_status))
                else:
                    axs[plot_idx].set_title('Episode {:d} | Success = {}'.format(episode_idx, success_status))
                plot_idx += 1

            # Hide unused subplots
            for idx in range(plot_idx, len(axs)):
                axs[idx].set_visible(False)

            plt.tight_layout(h_pad=5.0, rect=[0, 0, 1, 0.96])
            fig.suptitle('{:s} {:s} plot at Epoch {:d}'.format(self.method_configs.method_name, dataloader_type, epoch_idx),  fontsize=20, fontweight='bold', y=0.98)

            if fig_save_path:
                fig.savefig(fig_save_path)
                plt.close('all')   
            else:
                return {'{:s}_plot'.format(dataloader_type): {'loss': wandb.Image(fig)}}


    def test(self, model, dataloader, dataloader_type: str, loss_fn_in: CompositeLossFn = None):
        """
        This function computes test statistics for the model
        """
        model = model.to(self.device)
        model.eval()

        if loss_fn_in is None:
            if dataloader_type == 'eval':
                loss_fn = self.eval_loss_fn
            elif dataloader_type == 'test':
                loss_fn = self.test_loss_fn
        else:
            loss_fn = loss_fn_in

        with torch.no_grad():
            batch_loss_dict = None
            for episode_data in dataloader:

                episode_idx = episode_data['episode_idx'].item()
                if episode_idx in dataloader.dataset.traj_exclusion_list:
                    continue

                x_curr = episode_data['image_embs_tensor'].to(self.device).squeeze(0)
                output = model(x_curr)

                loss_fn_input_dict = self.method_configs.build_eval_loss_input(episode_data = episode_data, model_output = output, experiment_parameters = self.experiment_parameters, dataloader = dataloader)

                loss_dict = loss_fn.compute_loss(input_dict = loss_fn_input_dict)

                batch_loss_dict = utils.training_utils.track_batch_loss(    
                                    composite_loss_dict = loss_dict, 
                                    batch_size = x_curr.shape[0] - 1, # TODO
                                    batch_loss_dict = batch_loss_dict
                )
        
        epoch_loss_dict = utils.training_utils.compute_epoch_loss(batch_loss_dict = batch_loss_dict)
        return epoch_loss_dict