import os
import torch
import numpy as np
from torch.utils.data import Dataset
import logging
from typing import List, Any
import random
from methods import MethodConfigs

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


DATASET_REGISTRY = {}

def register_dataset(dataset_name):
    def decorator(cls):
        if dataset_name not in DATASET_REGISTRY:
            DATASET_REGISTRY[dataset_name] = cls
        return cls
    return decorator


@register_dataset(dataset_name='policy_eval_dataset')
class PolicyEvalDataset(Dataset):
    def __init__(self, mode:str, dataset_path_list: List[str], method_configs: MethodConfigs, input_processing: bool = False, input_stats: torch.Tensor = None, traj_exclusion_list: List[int] = [], num_requested_episodes: int = None, bellman_gamma: float = None, num_plots: int = None, method_specific_params: dict[str, Any] = {}, **kwargs):
        assert dataset_path_list, 'Dataset path list is empty'
        assert mode in ['samples', 'episodes'], 'Unknown mode {:s}'.format(mode)

        self.mode = mode
        self.method_configs = method_configs
        self.method_name = self.method_configs.method_name
        self.dataset_path_list = dataset_path_list
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.proprio_dim = kwargs['proprio_dim']

        self.num_dataset_blocks = 0
        self.data = {}
        for dataset_path in self.dataset_path_list:
            assert os.path.exists(dataset_path), 'Dataset block not found in {:s}'.format(dataset_path)
            data = torch.load(dataset_path)
            self.data.update(data)
            self.num_dataset_blocks += 1

        # # custom lx labels
        self.method_specific_params = method_specific_params

        # # value iteration baseline args
        # self.reward_normalization_constant = kwargs['reward_normalization_constant'] if 'reward_normalization_constant' in kwargs else None

        # # dist mc baseline args
        # self.num_bins = kwargs['num_bins'] if 'num_bins' in kwargs else None

        # traj truncation for training or testing 
        self.traj_truncation_arr = kwargs['traj_truncation_arr'] if 'traj_truncation_arr' in kwargs else None

        # meta data
        self.episode_data_key_arr = list(self.data.keys())
        self.all_episode_index_arr = [int(ep.split('_')[1]) for ep in self.episode_data_key_arr]

        self.traj_exclusion_list = traj_exclusion_list
        self.admissible_episode_index_arr = [idx for idx in self.all_episode_index_arr if idx not in self.traj_exclusion_list] # non excluded episodes idx

        self.num_admissible_episodes = len(self.admissible_episode_index_arr)

        self.bellman_gamma = bellman_gamma if bellman_gamma is not None else None

        # define which episodes can be sampled from the dataset
        if num_requested_episodes is not None and num_requested_episodes < self.num_admissible_episodes:
            assert num_requested_episodes > 0, 'Num train episode {:d} is less than 1'.format(num_requested_episodes)
            self.num_requested_episodes = num_requested_episodes
            
            # samples requested episodes indeices
            self.requested_episode_index_arr = random.sample(self.admissible_episode_index_arr, self.num_requested_episodes)

        elif num_requested_episodes is None or num_requested_episodes >= self.num_admissible_episodes:
            logger.info('Number of request episodes (= {:}) is none or it exceeds (or equal) the number of admissible episodes (= {:}). Use all admissible episodes'.format(num_requested_episodes, self.num_admissible_episodes))
            self.num_requested_episodes = self.num_admissible_episodes
            self.requested_episode_index_arr = self.admissible_episode_index_arr
        else:
            raise ValueError('Number of requested episodes {:d} is not permissible.'.format(num_requested_episodes))
        
        assert self.num_admissible_episodes >= self.num_requested_episodes, 'Number of admissible episode {:d} is less than num train episodes {:d}'.format(self.num_admissible_episodes, num_requested_episodes)

        # curate dataset
        self.method_configs.curate_dataset(self)

        # get the plotting episode indices
        if num_plots is not None:
            assert num_plots > 0, 'Number of plots ({:d}) must be greater than 0'.format(num_plots)
            if num_plots >= self.num_requested_episodes:
                self.num_plots = self.num_requested_episodes
                self.plot_episode_index_arr = self.requested_episode_index_arr
            else:
                self.num_plots = num_plots
                self.plot_episode_index_arr = random.sample(self.requested_episode_index_arr, self.num_plots)
        else:
            self.num_plots = None
        
        self.admissible_episode_index_arr.sort()
        self.requested_episode_index_arr.sort()
        if self.num_plots:
            self.plot_episode_index_arr.sort()

        # input processing (only standardization)
        if input_processing:
            if input_stats is None:
                method_configs.compute_input_stats(self)
            else:
                self.input_stats = input_stats 
            method_configs.input_standardization(self)

        logger.info('Dataset loaded, num traj = {:d}, num_success_traj = {:d}, percent success trajs = {:0.3f}, num total samples = {:d}'.format(self.num_requested_episodes, self.num_success_episode, self.num_success_episode / self.num_requested_episodes, len(self)))


    def __len__(self):
        if self.mode == 'samples':
            return self.method_configs.get_dataset_length(self)
        elif self.mode == 'episodes':
            return self.num_requested_episodes


    def __getitem__(self, index):
        if self.mode == 'samples':
            return self.method_configs.get_dataset_item(self, index)
        elif self.mode == 'episodes':
            index = self.requested_episode_index_arr[index]
            return self.data['episode_{:d}'.format(index)]
        

    def get_input_stats(self):
        assert hasattr(self, 'input_stats'), 'input_stats does not exist'
        return self.input_stats



@register_dataset(dataset_name='toy_dataset')
class ToyDataset(Dataset):
    def __init__(self, dataset_path: str, split: str, input_processing: bool = False, input_stats: torch.Tensor = None, **kwargs):
        if not os.path.exists(dataset_path):
            raise FileNotFoundError('Dataset not found in {:s}'.format(dataset_path))
        if split not in ['train', 'eval']:
            raise  ValueError("Split must be either 'train' or 'eval'.")
        self.data = torch.load(dataset_path)
        self.split = split

        self.x = self.data['x_{:s}'.format(self.split)]
        self.y = self.data['y_{:s}'.format(self.split)]

        if input_processing:
            if input_stats is None:
                self.compute_input_stats()
            else:
                self.input_stats = input_stats 
            self.input_standardization()

        assert self.x.shape[0] == self.y.shape[0], 'Inputs and outputs have different number of elements'

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        return self.x[index], self.y[index]
    
    def compute_input_stats(self):
        input_mean = torch.mean(self.x, dim = 0, keepdim = True)
        input_std = torch.std(self.x, dim = 0, keepdim = True)
        self.input_stats = {'input_mean': input_mean, 'input_std': input_std}

    def get_input_stats(self):
        assert hasattr(self, 'input_stats'), 'input_stats does not exist'
        return self.input_stats
    
    def input_standardization(self):
        """
        x' = (x - mean) / std
        """
        assert hasattr(self, 'input_stats'), 'input_stats does not exist'
        self.x = (self.x - self.input_stats['input_mean']) / self.input_stats['input_std']