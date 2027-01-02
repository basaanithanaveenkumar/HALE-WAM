"""Run configuration of the VITA toy experiment."""

from Navik_VLA.core.config.sections.vita.vita_model_config import VitaModelConfig
from Navik_VLA.core.config.sections.vita.vita_toy_config import VitaToyConfig
from Navik_VLA.core.config.sections.vita.vita_train_config import VitaTrainConfig

__all__ = ["VitaModelConfig", "VitaToyConfig", "VitaTrainConfig"]
