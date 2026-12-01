from habitat.config.default import Config as CN, get_config


def get_extended_config(path):
    config = get_config()
    config.defrost()
    config.TASK.ACTIONS.HIGHTOLOW = CN(dict(TYPE="MoveHighToLowAction"))
    config.DATASET.SUFFIX = ""
    config.DATASET.EPISODES_ALLOWED = None
    config.TASK.INSTRUCTION_SENSOR_UUID = "instruction"
    config.merge_from_file(path)
    config.freeze()
    return config
