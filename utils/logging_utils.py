import os
import wandb
import torch
import logging
import utils.io_utils

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class TrainingInfoLogger():
    """
    This class has two functionalities: 1) log training info to wandb, 2) save model ckpt
    """
    def __init__(self, log_stat_name_arr, wandb_entity, wandb_project, wandb_group, wandb_experiment_name, experiment_hyperparameters, print_stat_name_arr, wandb_experiment_note: str = None, wandb_dir: str = None):
        self.log_stat_name_arr = log_stat_name_arr # all logging stats
        self.print_stat_name_arr = print_stat_name_arr # only stats that will be printed during training
        self.wandb_run = wandb.init(
            project = wandb_project,
            entity = wandb_entity,
            group = wandb_group,
            name = wandb_experiment_name, 
            notes = wandb_experiment_note, 
            dir = wandb_dir if wandb_dir else 'wandb/'
        )
        self.experiment_hyperparameters = experiment_hyperparameters
        wandb_config_exlcusion_list = ['ckpt_dir', 'num_epochs_until_summary', 'num_epochs_until_ckpt']
        wandb_config = {k:v for k,v in experiment_hyperparameters.items() if k not in wandb_config_exlcusion_list}
        wandb.config.update(wandb_config)

        self.initialize_stats_dict()
        self.num_epochs_until_summary = experiment_hyperparameters['num_epochs_until_summary']
        self.num_epochs_until_ckpt = experiment_hyperparameters['num_epochs_until_ckpt']
        self.num_epochs_until_plot = experiment_hyperparameters['num_epochs_until_plot']
        self.ckpt_dir = experiment_hyperparameters['ckpt_dir']
        utils.io_utils.ensure_dir(self.ckpt_dir)
        
    def initialize_stats_dict(self):
        self.stats_dict = {stat_name: None for stat_name in self.log_stat_name_arr}

    def record_stats(self, stats_dict: dict):
        assert stats_dict, 'stats dict cannot be empty'
        for loss_name, loss_info in stats_dict.items():
            assert loss_name in self.stats_dict, 'stat name {:s} not registered.'.format(loss_name)
            self.stats_dict[loss_name] = loss_info['loss']

    def flush(self, epoch):
        self.wandb_run.log(self.stats_dict, step = epoch, commit = True)
        self.initialize_stats_dict() # clear the stats dict for fresh batch of stats recording
        logger.debug('At epoch {}, training stats dict flush to wandb.'.format(epoch))

    def finish(self):
        self.wandb_run.finish()

    def save_model_ckpt(self, model_ckpt, epoch):
        if isinstance(epoch, int):
            epoch = str(epoch)

        ckpt_path = os.path.join(self.ckpt_dir, 'model_ckpt_{:s}.pth'.format(epoch))
        torch.save(model_ckpt, ckpt_path)
        logger.debug('At epoch {:s}, model ckpt is saved to {:s}'.format(epoch, ckpt_path))

    def print_train_stats(self, epoch):
        log_str = 'Epoch {:d}'.format(epoch)
        for stat_name in self.print_stat_name_arr: 
            if stat_name in self.stats_dict and self.stats_dict[stat_name]:
                log_str += '|{:s}: {:.6f}'.format(stat_name, self.stats_dict[stat_name].item())
            else:
                log_str += '|{:s}: {:s}'.format(stat_name, 'Untracked')
                # logger.warning('Training stat {:s} is not in stats dict or has no value.'.format(stat_name))
        logger.info(log_str)



def setup_global_logger(logger, file, level=logging.INFO):

    formatter = logging.Formatter(
        fmt = "[%(asctime)s][%(filename)s|%(funcName)s|loc %(lineno)d][%(levelname)s] - %(message)s",
        datefmt = "%Y-%m-%d %H:%M:%S,%f"[:-3]
    )

    # steaming handler
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    # file handler
    file_handler = logging.FileHandler(file)
    file_handler.setFormatter(formatter)

    logger.handlers = [file_handler, handler]
    logger.setLevel(level)