"""Load configs/config.yaml and resolve paths relative to the project root."""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "configs", "config.yaml")


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Turn every value under "paths" into an absolute path.
    cfg["paths"] = {k: os.path.join(ROOT, v) for k, v in cfg["paths"].items()}
    return cfg


def abspath(relative):
    """Absolute path for a project-relative path such as 'datasets/LUMOS/...'."""
    return os.path.join(ROOT, relative)
