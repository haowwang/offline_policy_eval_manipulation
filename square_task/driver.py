import os, sys
from torch.utils.data import DataLoader
import logging
import yaml
import tyro
import dataclasses
from datetime import datetime
import torch
import numpy as np
import random
import argparse

# auxiliary modules 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import utils.logging_utils
import utils.io_utils
from utils.other_utils import fix_seed
import experiment
import dataio
import loss_fn
import methods
from replay_buffers import PrioritizedReplayBufferWrapper

# configs
from configs.model_config_class import ModelConfigs
from configs.train_config_class import TrainConfigs
from configs.experiment_config_class import ExperimentConfigs
from configs.dataset_config_class import DatasetConfigs
from configs.loss_config_class import CompositeLossFnConfigs
from configs.master_config_class import Args


def setup(config_path_dict):
    """
    This functions loads all config files and setup data saving
    """
    model_configs = utils.io_utils.load_config(cls = ModelConfigs, path = config_path_dict['model_configs_path'])
    train_configs = utils.io_utils.load_config(cls = TrainConfigs, path = config_path_dict['train_configs_path'])
    experiment_configs = utils.io_utils.load_config(cls = ExperimentConfigs, path = config_path_dict['experiment_configs_path'])
    dataset_configs = utils.io_utils.load_config(cls = DatasetConfigs, path = config_path_dict['dataset_configs_path'])
    loss_fn_configs = utils.io_utils.load_config(cls = CompositeLossFnConfigs, path = config_path_dict['loss_fn_configs_path'])
    args = tyro.cli(Args, default = Args(model_configs = model_configs, 
                                        train_configs = train_configs,
                                        experiment_configs= experiment_configs,
                                        dataset_configs=dataset_configs,
                                        loss_fn_configs = loss_fn_configs))
    
    # set up data saving directory 
    experiment_data_saving_dir = os.path.join(args.experiment_configs.method_name, args.experiment_configs.saving_base_dir, args.experiment_configs.experiment_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    args.experiment_configs.saving_dir = experiment_data_saving_dir
    utils.io_utils.ensure_dir(experiment_data_saving_dir) # create the experiment data saving dir 

    # save all experiment configs
    utils.io_utils.save_config(obj = args, path = os.path.join(experiment_data_saving_dir, 'configs.yaml')) 

    # setup logger
    logger = logging.getLogger()
    utils.logging_utils.setup_global_logger(logger=logger, file = os.path.join(experiment_data_saving_dir, 'log.txt'))
    logger.info(yaml.dump(dataclasses.asdict(args), sort_keys=False)) 

    # fix random seed
    fix_seed(args.experiment_configs.seed)

    return args, logger
    

def setup_dataset(args, method_configs):
    """
    This function sets up the dataset
    """
    dataset_type = args.dataset_configs.dataset_type

    if dataset_type not in dataio.DATASET_REGISTRY:
        raise ValueError('Dataset type {:s} is not registered.'.format(dataset_type))

    # load train 
    print('----------------loading train set--------------------')
    train_dataset_configs_dict = dataclasses.asdict(args.dataset_configs)
    if 'train_traj_truncation_arr_path' in train_dataset_configs_dict and train_dataset_configs_dict['train_traj_truncation_arr_path'] is not None:
        train_traj_truncation_arr = np.load(train_dataset_configs_dict['train_traj_truncation_arr_path'])
        print('Loaded train traj truncation arr from {:s}'.format(train_dataset_configs_dict['train_traj_truncation_arr_path']))
    train_dataset_configs_dict.update({'dataset_path_list': train_dataset_configs_dict['train_dataset_path_list'], 
                        'traj_exclusion_list': train_dataset_configs_dict['train_traj_exclusion_list'], 
                        'bellman_gamma': args.loss_fn_configs.train_loss_fns['Discounted_Reach_Bellman_Loss']['gamma'] if 'Discounted_Reach_Bellman_Loss' in args.loss_fn_configs.train_loss_fns else None,
                        'method_configs': method_configs, 
                        'mode': 'samples',
                        'traj_truncation_arr': train_traj_truncation_arr if 'train_traj_truncation_arr' in locals() else None,
                        })
    
    fix_seed(args.experiment_configs.seed)
    train_dataset = dataio.DATASET_REGISTRY[dataset_type](**train_dataset_configs_dict)

    train_dataloader = DataLoader(
            train_dataset,
            batch_size=args.train_configs.batch_size,
            shuffle=True,
            num_workers = 0,
            generator=torch.Generator().manual_seed(args.experiment_configs.seed)
        )

    # load eval 
    print('----------------loading eval set--------------------')
    eval_dataset_configs_dict = dataclasses.asdict(args.dataset_configs)
    if 'train_traj_truncation_arr_path' in eval_dataset_configs_dict and eval_dataset_configs_dict['train_traj_truncation_arr_path'] is not None:
        train_traj_truncation_arr = np.load(eval_dataset_configs_dict['train_traj_truncation_arr_path'])
        print('Loaded eval traj truncation arr from {:s}'.format(eval_dataset_configs_dict['train_traj_truncation_arr_path']))
    eval_dataset_configs_dict.update({
        'dataset_path_list': eval_dataset_configs_dict['eval_dataset_path_list'],
        'traj_exclusion_list': eval_dataset_configs_dict['eval_traj_exclusion_list'], 
        'num_plots': args.experiment_configs.num_eval_plots, 
        'bellman_gamma': args.loss_fn_configs.train_loss_fns['Discounted_Reach_Bellman_Loss']['gamma'] if 'Discounted_Reach_Bellman_Loss' in args.loss_fn_configs.train_loss_fns else None, 
        'method_configs': method_configs, 
        'mode': 'episodes',
        'traj_truncation_arr': train_traj_truncation_arr if 'train_traj_truncation_arr' in locals() else None
    })

    if args.dataset_configs.input_processing:
        eval_dataset_configs_dict.update({'input_stats': train_dataset.get_input_stats()})
    fix_seed(args.experiment_configs.seed)
    eval_dataset = dataio.DATASET_REGISTRY[dataset_type](**eval_dataset_configs_dict)
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=1,
        shuffle=False,
    )

    # load test dataset
    print('----------------loading test set--------------------')
    test_dataset_configs_dict = dataclasses.asdict(args.dataset_configs)
    if 'test_traj_truncation_arr_path' in test_dataset_configs_dict and test_dataset_configs_dict['test_traj_truncation_arr_path'] is not None:
        test_traj_truncation_arr = np.load(test_dataset_configs_dict['test_traj_truncation_arr_path'])
        print('Loaded test traj truncation arr from {:s}'.format(test_dataset_configs_dict['test_traj_truncation_arr_path']))
    test_dataset_configs_dict.update({'dataset_path_list': test_dataset_configs_dict['test_dataset_path_list'],
                        'traj_exclusion_list': test_dataset_configs_dict['test_traj_exclusion_list'], 
                        'num_plots': args.experiment_configs.num_test_plots,
                        'num_requested_episodes': 100,
                        'bellman_gamma': args.loss_fn_configs.train_loss_fns['Discounted_Reach_Bellman_Loss']['gamma'] if 'Discounted_Reach_Bellman_Loss' in args.loss_fn_configs.train_loss_fns else None,
                        'method_configs': method_configs,
                        'mode': 'episodes',
                        'traj_truncation_arr': test_traj_truncation_arr if 'test_traj_truncation_arr' in locals() else None
                        })
    if args.dataset_configs.input_processing:
        test_dataset_configs_dict.update({'input_stats': train_dataset.get_input_stats()})
    fix_seed(args.experiment_configs.seed)
    test_dataset = dataio.DATASET_REGISTRY[dataset_type](**test_dataset_configs_dict)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
    )

    # set up replay buffer
    if args.dataset_configs.use_per == True:
        replay_buffer = PrioritizedReplayBufferWrapper(
            alpha = args.dataset_configs.alpha,
            beta_start = args.dataset_configs.beta_start,
            beta_end = args.dataset_configs.beta_end,
            max_buffer_capacity = args.dataset_configs.replay_buffer_capacity,
            batch_size = args.train_configs.batch_size
        )
    else:
        replay_buffer = None

    return train_dataloader, eval_dataloader, test_dataloader, replay_buffer


def setup_experiment(args, method_configs):
    """
    This function sets up the loss function and the experiment class
    """

    # set up train loss function
    train_loss_fn = loss_fn.CompositeLossFn(loss_fn_info_arr = [v for k, v in args.loss_fn_configs.train_loss_fns.items()])

    # set up eval loss fns
    eval_loss_fn_info_dict = args.loss_fn_configs.eval_loss_fns
    for key in eval_loss_fn_info_dict:
        if key == "Success_Episode_Metrics":
            eval_loss_fn_info_dict[key]['effective_horizon'] = args.experiment_configs.experiment_effective_horizon
        if key == "Failure_Episode_Metrics":
            eval_loss_fn_info_dict[key]['effective_horizon'] = args.experiment_configs.experiment_effective_horizon
    eval_loss_fn = loss_fn.CompositeLossFn(loss_fn_info_arr=[v for k, v in eval_loss_fn_info_dict.items()])

    # set up test loss fns
    test_loss_fn_info_dict = args.loss_fn_configs.test_loss_fns
    for key in test_loss_fn_info_dict:
        if key == "Success_Episode_Metrics":
            test_loss_fn_info_dict[key]['effective_horizon'] = args.experiment_configs.experiment_effective_horizon
        if key == "Failure_Episode_Metrics":
            test_loss_fn_info_dict[key]['effective_horizon'] = args.experiment_configs.experiment_effective_horizon
    test_loss_fn = loss_fn.CompositeLossFn(loss_fn_info_arr=[v for k, v in test_loss_fn_info_dict.items()])

    experiment_hyperparameters = dataclasses.asdict(args.train_configs)
    experiment_hyperparameters.update({
                'ckpt_dir': os.path.join(args.experiment_configs.saving_dir, 'ckpt'),
                'seed': args.experiment_configs.seed,
                'num_per_grad_steps': args.dataset_configs.num_per_grad_steps})
    
    log_stat_name_arr = train_loss_fn.loss_fn_name_arr + eval_loss_fn.loss_fn_name_arr + test_loss_fn.loss_fn_name_arr + ['eval_plot', 'test_plot']
    print_stat_name_arr = train_loss_fn.loss_fn_name_arr
    
    if args.experiment_configs.method_name in ['our_method', 'value_iteration_baseline']:
        experiment_hyperparameters.update({'bellman_gamma': args.loss_fn_configs.train_loss_fns['Discounted_Reach_Bellman_Loss']['gamma']})

    experiment_parameters = {
        'experiment_effective_horizon': args.experiment_configs.experiment_effective_horizon,
        'experiment_max_horizon': args.experiment_configs.experiment_max_horizon,
    }
    experiment_parameters.update(args.dataset_configs.method_specific_params)

    train_info_logger = utils.logging_utils.TrainingInfoLogger(
                                            log_stat_name_arr = log_stat_name_arr, 
                                            print_stat_name_arr = print_stat_name_arr,
                                            wandb_entity = args.experiment_configs.wandb_entity, 
                                            wandb_project = args.experiment_configs.wandb_project, 
                                            wandb_group = args.experiment_configs.wandb_group, 
                                            wandb_experiment_name = args.experiment_configs.experiment_name, 
                                            experiment_hyperparameters = experiment_hyperparameters,
                                            wandb_experiment_note = args.experiment_configs.wandb_experiment_note,
                                            wandb_dir = args.experiment_configs.saving_dir
                                            )
    
    experiment_instance = experiment.PolicyEvalExperiment(name = args.experiment_configs.experiment_name, 
                                    mode = args.experiment_configs.experiment_mode,
                                    method_configs = method_configs, 
                                    experiment_parameters = experiment_parameters,
                                    device = args.experiment_configs.device,
                                    train_info_logger = train_info_logger,
                                    train_loss_fn = train_loss_fn, 
                                    eval_loss_fn = eval_loss_fn,
                                    test_loss_fn = test_loss_fn
                                    )
    
    return experiment_instance

    

def main(method_name):

    print('Starting experiment for method {:s}'.format(method_name))
    # load the configs
    config_path_dict = {
        'experiment_configs_path': '{:s}/configs/experiment_configs.yaml'.format(method_name),
        'train_configs_path': '{:s}/configs/train_configs.yaml'.format(method_name),
        'model_configs_path': '{:s}/configs/model_configs.yaml'.format(method_name),
        'dataset_configs_path': '{:s}/configs/dataset_configs.yaml'.format(method_name),
        'loss_fn_configs_path': '{:s}/configs/loss_fn_configs.yaml'.format(method_name)
    }
    args, logger = setup(config_path_dict)

    logger.info('Start experiment {:s}'.format(args.experiment_configs.experiment_name))

    # load model
    model = utils.training_utils.load_model_from_configs(args.model_configs, seed = args.experiment_configs.seed)
    logger.info('Model initialized.')

    # set up methods
    method_configs = methods.get_method_configs(method_name=args.experiment_configs.method_name)

    train_dataloader, eval_dataloader, test_dataloader, replay_buffer = setup_dataset(args = args, method_configs = method_configs)

    experiment_instance = setup_experiment(args, method_configs = method_configs)

    logger.info('Training starts')
    model = experiment_instance.train(model = model,
                    train_dataloader = train_dataloader,
                    eval_dataloader = eval_dataloader,
                    test_dataloader = test_dataloader,
                    replay_buffer = replay_buffer)
    logger.info('Train Complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a policy evaluation model', add_help=False)
    parser.add_argument('--method-name', '--method_name', dest='method_name', type=str, default='our_method',
                       choices=['our_method', 'value_iteration_baseline', 'mc_baseline', 'mc_dist_baseline',
                               'basic_classification_baseline', 'basic_regression_baseline'],
                       help='Method to train')
    parser.add_argument('--gpu', dest='gpu', type=int, default=0,
                       help='Index of the CUDA device to train on (e.g. 1 for cuda:1)')

    # Parse only known args, leaving the rest for tyro
    cmd_args, remaining_args = parser.parse_known_args()

    # Must be set before any CUDA context is created, so 'cuda' below maps to this physical GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cmd_args.gpu)

    sys.argv = [sys.argv[0]] + remaining_args

    main(method_name=cmd_args.method_name)