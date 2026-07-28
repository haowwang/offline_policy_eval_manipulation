import sys, os
import yaml
from dataclasses import fields, is_dataclass


def _dict_to_dataclass(cls, data):
    """Recursively convert nested dicts to dataclasses"""
    if not is_dataclass(cls):
        return data

    if data is None:
        return None

    fieldtypes = {f.name: f.type for f in fields(cls)}
    converted_data = {}

    for key, value in data.items():
        if key in fieldtypes:
            field_type = fieldtypes[key]
            # Check if the field type is a dataclass
            if is_dataclass(field_type):
                converted_data[key] = _dict_to_dataclass(field_type, value)
            # Handle List[dataclass] if needed
            elif hasattr(field_type, '__origin__') and field_type.__origin__ is list:
                # Get the type inside List (e.g., List[LossFnConfigs] -> LossFnConfigs)
                if hasattr(field_type, '__args__'):
                    item_type = field_type.__args__[0]
                    if is_dataclass(item_type):
                        converted_data[key] = [_dict_to_dataclass(item_type, item) for item in value]
                    else:
                        converted_data[key] = value
                else:
                    converted_data[key] = value
            else:
                converted_data[key] = value

    return cls(**converted_data)


def load_config_with_overrides(cls, base_path: str, override_path: str):
    """Load a base config YAML, then shallow-merge any overrides on top."""
    base_data = {}
    if os.path.exists(base_path):
        with open(base_path) as f:
            base_data = yaml.safe_load(f) or {}

    override_data = {}
    if os.path.exists(override_path):
        with open(override_path) as f:
            override_data = yaml.safe_load(f) or {}

    if not base_data and not override_data:
        raise FileNotFoundError(f"Neither base config ({base_path}) nor override config ({override_path}) found.")

    base_data.update(override_data)
    return _dict_to_dataclass(cls, base_data)


def load_config(cls, path: str):
    with open(path) as f:
        data = yaml.safe_load(f)
    return _dict_to_dataclass(cls, data)


def save_config(obj, path: str):
    from dataclasses import asdict, is_dataclass
    if not is_dataclass(obj):
        raise TypeError("save_config expects a dataclass instance.")

    data = asdict(obj)
    with open(path, "w") as f:
        yaml.safe_dump(data, f)


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)