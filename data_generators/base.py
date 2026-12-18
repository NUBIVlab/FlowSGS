import logging
from abc import ABC, abstractmethod

import numpy as np
import torch
from omegaconf import DictConfig

from utils.logger import setup_logger
from utils.name import *


class BaseDataGenerator(ABC):
    def __init__(self, operator: DictConfig, dataset: DictConfig, n_vis: int=20, seed: int=0, **kwargs):
        self.operator_config = operator
        self.data_config = dataset
        self.name_data = get_name_data(self.data_config)
        self.name_operator = get_name_operator(self.operator_config)
        self.data_path = self.data_config.data_path
        self.logger = setup_logger("Data Generator", level=logging.INFO)
        self.n_vis = n_vis
        self.seed = seed

    def seed_sample(self, sample_idx: int):
        """Reseed every RNG used to draw one sample, so that a sample is a function of
            (`seed`, `sample_idx`) alone. Regenerating a single index, a subset, or a longer
            run then reproduces exactly the same problem instance.

            Both global RNGs are seeded: numpy's draws the random motion blur trajectory
            (`utils.motionblur`), torch's draws the measurement noise (`BaseOperator.__call__`).

            `seed=None` generates unseeded, the behaviour from before seeding existed: the RNGs
            are left untouched and each run draws fresh data. Such data carries no `seed=` tag
            in its name (`get_name_operator`), so it never collides with seeded data -- but two
            unseeded runs share one path and the second overwrites the first.

            Parameters:
                sample_idx (int): index of the sample about to be generated.
        """
        if self.seed is not None:
            sample_seed = int(np.random.SeedSequence([self.seed, sample_idx]).generate_state(1)[0])
            np.random.seed(sample_seed)
            torch.manual_seed(sample_seed)

    @abstractmethod
    def generate_data(self):
        raise NotImplementedError("Subclasses must implement this method.")
      
    