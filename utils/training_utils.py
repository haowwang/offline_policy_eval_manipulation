import sys, os
import torch
import dataclasses
from configs.master_config_class import Args
from utils.io_utils import load_config

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network

def track_batch_loss(composite_loss_dict: dict, batch_size: int, batch_loss_dict: dict = None) -> dict:
    assert batch_size > 0, 'batch size must be greater than 0'
    if batch_loss_dict is None:
        batch_loss_dict = {
            loss_name: {'batch_loss_list': [individual_loss_dict['loss']], 'batch_size_list': [batch_size]} for loss_name, individual_loss_dict in composite_loss_dict.items()
        }
    else:
        for loss_name, individual_loss_dict in composite_loss_dict.items():
            batch_loss_dict[loss_name]['batch_loss_list'].append(individual_loss_dict['loss'])
            batch_loss_dict[loss_name]['batch_size_list'].append(batch_size)
    return batch_loss_dict


def compute_epoch_loss(batch_loss_dict, device = torch.device('cuda')) -> dict:
    assert batch_loss_dict, 'batch loss dict is empty'
    epoch_loss_dict = {}
    for loss_name, batch_loss_batch_size_dict in batch_loss_dict.items():
        batch_loss_tensor = torch.stack(batch_loss_batch_size_dict['batch_loss_list']).reshape(-1, 1)
        batch_size_tensor = torch.tensor(batch_loss_batch_size_dict['batch_size_list'], device = device).reshape(-1, 1)
        batch_loss_batch_size_tensor = torch.cat((batch_loss_tensor, batch_size_tensor), dim = 1)

        # filter out the nan loss values. get nan mask
        nan_loss_mask = torch.isnan(batch_loss_batch_size_tensor[:, 0])
        epoch_loss_dict[loss_name] = {'loss': 
            (torch.sum(batch_loss_batch_size_tensor[~nan_loss_mask, 0] * batch_loss_batch_size_tensor[~nan_loss_mask, 1]) / torch.sum(batch_loss_batch_size_tensor[~nan_loss_mask, 1])).reshape(1,)
        }

    return epoch_loss_dict


def load_model_from_configs(model_configs, seed: int = None):
    model_type = model_configs.model_type
    model_configs_dict = dataclasses.asdict(model_configs)
    model_configs_dict.update({'seed': seed if seed is not None else 1})
    model = network.MODEL_REGISTRY[model_type](**model_configs_dict)
    return model


def load_lx_label_network(lx_label_network_path, device):
    # config the lx label network
    lx_label_network_config_path = "/".join(lx_label_network_path.split("/")[:-2])
    lx_label_network_config_path = os.path.join(lx_label_network_config_path, 'configs.yaml')
    lx_label_network_configs = load_config(cls = Args, path = lx_label_network_config_path).model_configs
    lx_label_network = load_model_from_configs(model_configs = lx_label_network_configs)

    # load weights for the lx label netwrok
    lx_model_ckpt = torch.load(lx_label_network_path, map_location='cpu')
    lx_label_network.load_state_dict(lx_model_ckpt['model'])
    lx_label_network.to(device)

    return lx_label_network