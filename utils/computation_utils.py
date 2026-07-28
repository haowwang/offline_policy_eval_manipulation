import torch
import numpy as np

def compute_bellman_update_target(v_x_next, l_x, bellman_gamma: float, method_name:str):
    """
    This function computes the bellman update target using various definitions of Bellman Equation
    """
    # process input
    is_numpy = False
    if isinstance(v_x_next, np.ndarray):
        v_x_next = torch.from_numpy(v_x_next)
        l_x = torch.from_numpy(l_x)
        is_numpy = True

    if method_name == 'our_method':
        bellman_target = (1 - bellman_gamma) * l_x + bellman_gamma * torch.minimum(l_x, v_x_next)
    elif method_name == 'value_iteration_baseline':
        bellman_target = l_x + bellman_gamma * v_x_next

    if is_numpy: 
        bellman_target = bellman_target.numpy()

    return bellman_target


def compute_bellman_update_target_episopde(v_x, l_x, bellman_gamma, method_name):

    use_numpy = False
    if isinstance(v_x, np.ndarray):
        v_x = torch.from_numpy(v_x)
        l_x = torch.from_numpy(l_x)
        use_numpy = True

    bellman_update_target = torch.zeros((v_x.shape[0], 1))
    bellman_update_target[-1] = v_x[-1]
    for idx in range(v_x.shape[0] - 2, -1, -1):
        bellman_update_target[idx] = compute_bellman_update_target(v_x_next = v_x[idx + 1], l_x = l_x[idx], bellman_gamma = bellman_gamma, method_name = method_name)
    
    if use_numpy == True:
        bellman_update_target = bellman_update_target.numpy()

    return bellman_update_target


def compute_bellman_pass_through_update_target(v_x_next, l_x, bellman_gamma: float, method_name:str):
    """
    This function computes the bellman update target using various definitions of Bellman Equation
    """
    # process input
    is_numpy = False
    if isinstance(v_x_next, np.ndarray):
        v_x_next = torch.from_numpy(v_x_next)
        l_x = torch.from_numpy(l_x)
        is_numpy = True

    if method_name == 'our_method':
        bellman_target = (1 - bellman_gamma) + bellman_gamma * torch.minimum(l_x, v_x_next)
    elif method_name == 'value_iteration_baseline':
        bellman_target = l_x + bellman_gamma * v_x_next

    if is_numpy: 
        bellman_target = bellman_target.numpy()

    return bellman_target


def compute_bellman_pass_through_update_target_episopde(v_x, l_x, bellman_gamma, method_name):

    use_numpy = False
    if isinstance(v_x, np.ndarray):
        v_x = torch.from_numpy(v_x)
        l_x = torch.from_numpy(l_x)
        use_numpy = True

    bellman_update_target = torch.zeros((v_x.shape[0], 1))
    bellman_update_target[-1] = v_x[-1]
    for idx in range(v_x.shape[0] - 2, -1, -1):
        bellman_update_target[idx] = compute_bellman_pass_through_update_target(v_x_next = v_x[idx + 1], l_x = l_x[idx], bellman_gamma = bellman_gamma, method_name = method_name)
    
    if use_numpy == True:
        bellman_update_target = bellman_update_target.numpy()

    return bellman_update_target


def compute_steps_until_success(values: torch.Tensor, bellman_gamma: float, method_name: str, reward_normalization_constant: int = None):
    """
    This function computes the predicted number of steps until success using definitions of the value function of interest
    """
    # process input
    is_numpy = False
    if isinstance(values, np.ndarray):
        values = torch.from_numpy(values)
        is_numpy = True
    if isinstance(bellman_gamma, float):
        bellman_gamma = torch.tensor([bellman_gamma], device = values.device)
    if method_name in ['value_iteration_baseline', 'mc_baseline', 'mc_dist_baseline']:
        assert reward_normalization_constant is not None, 'reward normalization constant is missing for *{:s}* in num steps until success computation'.format(method_name)
    
    if method_name in ['our_method', 'basic_regression_baseline']:
        steps_until_success = torch.ceil(torch.log(0.5 * (1 - values)) / torch.log(bellman_gamma))
    elif method_name == 'value_iteration_baseline':
        values = values * reward_normalization_constant
        steps_until_success = torch.ceil(torch.log(1 + (1 - bellman_gamma.item()) * values) / torch.log(bellman_gamma))
    elif method_name == 'basic_classification_baseline':
        return torch.full(size = values.shape, fill_value = float('nan'))
    elif method_name in ['mc_baseline', 'mc_dist_baseline']:
        values = -values * reward_normalization_constant
        steps_until_success = torch.ceil(values)

    if is_numpy:
        steps_until_success = steps_until_success.cpu().numpy()

    return steps_until_success


def compute_values_from_steps_until_success(steps_until_success: torch.Tensor, bellman_gamma: float, method_name: str):

    if method_name == 'our_method':
        values = 1 - 2 * torch.pow(input = torch.tensor([bellman_gamma]), exponent = steps_until_success)
        return values
    else:
        raise NotImplementedError('Compute values from steps until success not implemented for method *{:s}*'.format(method_name))


def convert_logits_to_binary_labels(logits: torch.Tensor, conversion_threshold: float):
    pred_probs = torch.sigmoid(logits)
    pred_binary = (pred_probs >= conversion_threshold).int()
    return pred_binary


def convert_logits_to_reachability_labels(logits: torch.Tensor, conversion_threshold: float = 0.5):
    binary_labels = convert_logits_to_binary_labels(logits = logits, conversion_threshold = conversion_threshold)
    reachability_labels = torch.ones_like(binary_labels)
    reachability_labels[binary_labels == 1] = -1
    return reachability_labels


def convert_logits_to_values(logits: torch.Tensor, bin_edges: torch.Tensor):

    use_numpy = False
    if isinstance(logits, np.ndarray):
        logits = torch.from_numpy(logits)
        bin_edges = torch.from_numpy(bin_edges)
        use_numpy = True

    # Apply softmax to get probabilities
    probs = torch.softmax(logits, dim=-1)  # [batch_size, num_bins]
    
    # Compute bin centers from bin edges
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0  # [num_bins]
    
    # Compute expected value: sum of (bin_center * probability)    
    predicted_values = torch.sum(probs * bin_centers.unsqueeze(0), dim=-1, keepdim=True)  # [batch_size, 1]
    
    if use_numpy == True:
        predicted_values = predicted_values.numpy()
        
    return predicted_values


def get_traj_truncation_start_idx(traj_truncation_arr:np.ndarray, episode_idx)-> int:
    # Search for episode_idx in first column
    matching_rows = np.where(traj_truncation_arr[:, 0] == episode_idx)[0]
    
    if len(matching_rows) > 0:
        row_idx = matching_rows[0]
        truncation_start_idx = int(traj_truncation_arr[row_idx, 1])
        return truncation_start_idx
    else:
        return None
    

def compute_composite_metric(success_metric, failure_metric, predictive_step_metric, task_effective_horizon):
    return (success_metric + failure_metric) / 2