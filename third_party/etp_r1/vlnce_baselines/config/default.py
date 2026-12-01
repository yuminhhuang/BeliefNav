from habitat.config.default import Config as CN
from habitat_extensions.config.default import get_extended_config
import yaml


def get_config(path):
    with open(path) as stream:
        config = CN(yaml.safe_load(stream))
    config.TASK_CONFIG = get_extended_config(config.BASE_TASK_CONFIG_PATH)
    config.freeze()
    return config
