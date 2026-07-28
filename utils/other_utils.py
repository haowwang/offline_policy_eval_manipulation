import numpy as np
import random
import torch


def check_method_name(method_name):
    method_name_arr = ['our_method', 'value_iteration_baseline', 'basic_classification_baseline', 'basic_regression_baseline']
    if method_name in method_name_arr:
        return True
    else:
        return False
    

def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False