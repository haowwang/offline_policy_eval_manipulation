import torch.nn as nn
import torch
from torchvision.models import resnet18, ResNet18_Weights

MODEL_REGISTRY = {}

def register_model(model_name):
    def decorator(cls):
        if not issubclass(cls, nn.Module):
            raise TypeError('Class {:s} is not a child class of torch.nn.Module'.format(cls.__name__))
        if model_name not in MODEL_REGISTRY: # model not in registry, add
            MODEL_REGISTRY[model_name] = cls 
        return cls
    return decorator


def get_model(model_name: str, **kwargs) -> nn.Module:
    if model_name not in MODEL_REGISTRY:
        raise KeyError('Model {:s} is not in model registry.'.format(model_name))
    else:
        model_class = MODEL_REGISTRY[model_name]
        return model_class(**kwargs)


@register_model(model_name='mlp')
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers, num_neurons_per_layer, act_fn, use_layer_norm: bool = False, **kwargs):
        super().__init__()

        self.seed = kwargs['seed'] if 'seed' in kwargs else 0

        assert num_layers > 0
        self.num_layers = num_layers

        assert num_neurons_per_layer > 0
        self.num_neurons_per_layer = num_neurons_per_layer

        assert input_dim > 0
        self.input_dim = input_dim

        assert output_dim > 0
        self.output_dim = output_dim

        self.use_layer_norm = use_layer_norm

        assert act_fn in ['relu', 'gelu', 'elu', 'sine']
        if act_fn == 'relu':
            self.act_fn = nn.ReLU()
        elif act_fn == 'gelu':
            self.act_fn = nn.GELU()
        elif act_fn == 'elu':
            self.act_fn = nn.ELU()
        else:
            raise NotImplementedError('Activation function {:s} not implemented'.format(act_fn))
    
        layers = [nn.Linear(in_features = self.input_dim, out_features = self.num_neurons_per_layer), 
                self.act_fn]
        for _ in range(self.num_layers - 1):
            layers.append(nn.Linear(in_features = self.num_neurons_per_layer, out_features = self.num_neurons_per_layer))
            if self.use_layer_norm:
                layers.append(nn.LayerNorm(self.num_neurons_per_layer))
            layers.append(self.act_fn)            
        layers += [nn.Linear(in_features = self.num_neurons_per_layer, out_features = self.output_dim)]

        self.network = nn.Sequential(*layers)

        # self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, generator = torch.Generator().manual_seed(self.seed))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.network(x)